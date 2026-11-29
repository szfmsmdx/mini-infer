#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <nlohmann/json.hpp>
#include <picosha2.h>
#ifdef GPT_CHECKPOINT_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/autograd.h"
#include "mini_infer/io/checkpoint.h"
#include "mini_infer/models/gpt.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"

namespace {

using namespace mtensor;
namespace fs = std::filesystem;

#ifdef GPT_CHECKPOINT_TEST_CUDA
constexpr Device kLoadDevice = Device::kCUDA;
#else
constexpr Device kLoadDevice = Device::kCPU;
#endif

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void CheckTensor(const Tensor& actual, const Tensor& expected, const char* message) {
    Check(actual.shape() == expected.shape() && actual.dtype() == Dtype::kFloat32 &&
              actual.device() == Device::kCPU,
          message);
    Check(std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0, message);
}

void CheckV1Parameters(const GPT& model, std::uint32_t seed) {
    const auto config = ModelDimensions(model.config());
    const auto parameters = static_cast<const Module&>(model).parameters();
    Check(parameters.size() == 8u * config.layers + 2u, "GPT v1 parameter count");

    // 按旧格式逐个核对。Q/K/V 形状相同，必须用不同的值验证顺序。
    std::mt19937 rng(seed);
    std::size_t next = 0;
    const auto check = [&](const std::vector<int>& shape, float stddev, const char* message) {
        std::size_t count = 1;
        for (int dimension : shape) count *= dimension;
        std::vector<float> expected(count, 1.0f);
        if (stddev > 0.0f) {
            std::normal_distribution<float> normal(0.0f, stddev);
            for (float& value : expected) value = normal(rng);
        }
        const Tensor& actual = parameters[next++];
        Check(actual.requires_grad(), "GPT parameter must retain gradients");
        CheckTensor(actual, Tensor(expected.data(), shape, Dtype::kFloat32), message);
    };

    constexpr float regular = 0.02f;
    const float residual = regular / std::sqrt(2.0f * config.layers);
    const int c = config.channels;
    check({config.vocab_size, c}, regular, "GPT v1 token embedding");
    for (int i = 0; i < config.layers; ++i) {
        check({c}, 0.0f, "GPT v1 attention norm");
        check({c, c}, regular, "GPT v1 Q weights");
        check({c, c}, regular, "GPT v1 K weights");
        check({c, c}, regular, "GPT v1 V weights");
        check({c, c}, residual, "GPT v1 attention projection");
        check({c}, 0.0f, "GPT v1 MLP norm");
        check({4 * c, c}, regular, "GPT v1 MLP expand");
        check({c, 4 * c}, residual, "GPT v1 MLP contract");
    }
    check({c}, 0.0f, "GPT v1 final norm");
}

void CheckModuleTraversal(const Model& model) {
    const auto& children = model.named_children();
    Check(children.size() == static_cast<std::size_t>(ModelDimensions(model.config()).layers) + 2,
          "GPT must enumerate only its direct children");
    Check(children.front().first == "token_embedding" && children[1].first == "decoder_0" &&
              children.back().first == "final_norm",
          "GPT child registration order");

    const auto& decoder_children = children[1].second->named_children();
    Check(decoder_children.size() == 8 && decoder_children[1].first == "q",
          "Decoder child registration order");
    const Module& q = *decoder_children[1].second;
    Check(q.named_children().empty(), "Linear weight is a parameter, not a child module");
    const auto q_params = q.parameters();
    Check(q_params.size() == 1, "Linear without bias has only one parameter");

    const auto parameters = model.parameters();
    Check(parameters.size() == 8u * ModelDimensions(model.config()).layers + 2u, "GPT recursive parameter count");
    Check(parameters[2].data_ptr() == q_params.front().data_ptr(),
          "Recursive traversal must return the original child weight");

    std::ostringstream linear_out;
    q.print(linear_out);
    Check(linear_out.str() == "Linear\n", "Standalone module print must use its own name");

    std::ostringstream out;
    model.print(out);
    const auto description = out.str();
    Check(description.find("GPT\n  token_embedding: Embedding\n") == 0 &&
              description.find("\n  decoder_0: SimpleDecoderLayer\n") != std::string::npos &&
              description.find("\n    q: Linear\n") != std::string::npos &&
              description.find("weight") == std::string::npos,
          "Model print must show the module tree without its weights");
}

void CheckNamedCheckpoint(const fs::path& directory, const GPT& model, const BPETokenizer& tokenizer) {
    SaveCheckpoint(directory, model, tokenizer);
    SaveCheckpoint(directory, model, tokenizer);
    const auto manifest_path = directory / "config/manifest.json";
    auto manifest = nlohmann::json::parse(std::ifstream(manifest_path));
    const auto id = std::to_string(manifest.at("generation").get<std::uint64_t>());
    const auto config_name = "config/model-" + id + ".json";
    const auto config = LoadModelConfig(directory / config_name);
    Check(std::holds_alternative<GPTConfig>(config), "Checkpoint architecture");

    auto restored = LoadCheckpoint(config, directory, kLoadDevice);
    const auto weights = model.named_parameters();
    const auto loaded = restored.model->named_parameters();
    Check(restored.tokenizer->encode("dca") == tokenizer.encode("dca"), "Named checkpoint BPE rules");
    Check(weights.size() == loaded.size(), "Named checkpoint parameter count");
    for (std::size_t i = 0; i < weights.size(); ++i) {
        Check(loaded[i].first == weights[i].first, "Named checkpoint parameter name");
        CheckTensor(loaded[i].second.to(Device::kCPU), weights[i].second, "Named checkpoint parameter");
    }

    const ByteTokenizer wrong_vocab("abcd");
    bool rejected = false;
    try {
        SaveCheckpoint(directory, model, wrong_vocab);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Check(rejected, "Accepted a tokenizer with the wrong vocabulary size");

    // 逐个改一个字节，长度不变；加载器应在解析该文件之前指出摘要不符。
    const auto& hashes = manifest.at("sha256");
    Check(hashes.size() == 4, "Expected checksums for all checkpoint files");
    for (auto it = hashes.begin(); it != hashes.end(); ++it) {
        const auto path = directory / it.key();
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        char original;
        file.get(original);
        file.seekp(0);
        file.put(static_cast<char>(original ^ 1));
        file.flush();
        bool mismatch = false;
        try {
            (void)LoadCheckpoint(directory, kLoadDevice);
        } catch (const std::runtime_error& e) {
            mismatch = std::string(e.what()) == "SHA-256 mismatch: " + it.key();
        }
        Check(mismatch, "Modified file passed checkpoint integrity check");
        file.seekp(0);
        file.put(original);
    }

    // 交换 Q/K 的索引后同步更新摘要，独立验证权重仍按参数名装载。
    auto fields = nlohmann::json::parse(std::ifstream(directory / config_name));
    for (auto& entry : fields.at("parameters")) {
        auto& name = entry.at("name");
        if (name == "decoder_0.q.weight")
            name = "decoder_0.k.weight";
        else if (name == "decoder_0.k.weight")
            name = "decoder_0.q.weight";
    }
    const auto bytes = fields.dump();
    std::ofstream(directory / config_name, std::ios::binary) << bytes;
    manifest["sha256"][config_name] = picosha2::hash256_hex_string(bytes);
    std::ofstream(manifest_path) << manifest;
    auto swapped = LoadCheckpoint(directory, kLoadDevice);
    const auto after = swapped.model->parameters();
    CheckTensor(after[2].to(Device::kCPU), model.parameters()[3], "Q must follow its checkpoint name");
    CheckTensor(after[3].to(Device::kCPU), model.parameters()[2], "K must follow its checkpoint name");

    // 字节词表只有一个文件；覆盖同目录的 BPE checkpoint 后不应遗留合并规则。
    const std::string corpus("a\0\xff", 3);
    const ByteTokenizer byte_tokenizer(corpus);
    GPT byte_model(GPTConfig{byte_tokenizer.vocab_size(), 6, 8, 2, 1}, Device::kCPU);
    SaveCheckpoint(directory, byte_model, byte_tokenizer);
    auto byte_checkpoint = LoadCheckpoint(directory, kLoadDevice);
    const auto ids = byte_tokenizer.encode(corpus);
    Check(byte_checkpoint.tokenizer->encode(corpus) == ids && byte_checkpoint.tokenizer->decode(ids) == corpus,
          "Byte checkpoint changed token IDs");
    Check(!fs::exists(directory / "tokenizer" / ("merges-" + id + ".json")), "Obsolete BPE rules remain");

    const auto standalone = directory / "standalone";
    tokenizer.save(standalone);
    const auto independent = Tokenizer::load(standalone);
    Check(independent->encode("dca") == tokenizer.encode("dca"), "Standalone tokenizer round trip");
}

// MIGPT02 fixture: magic, five dimensions, ordered merge pairs, then raw CPU weights.
void WriteLegacyFixture(const fs::path& path, const GPT& model, const BPETokenizer& tokenizer) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("MIGPT02\n", 8);
    const auto config = ModelDimensions(model.config());
    const std::array<std::int32_t, 5> dims{config.vocab_size, config.context_length, config.channels,
                                           config.heads, config.layers};
    out.write(reinterpret_cast<const char*>(dims.data()), dims.size() * sizeof(dims[0]));
    for (const auto& [left, right] : tokenizer.merges()) {
        out.write(reinterpret_cast<const char*>(&left), sizeof(left));
        out.write(reinterpret_cast<const char*>(&right), sizeof(right));
    }
    for (const Tensor& weight : model.parameters()) {
        out.write(static_cast<const char*>(weight.data_ptr()), weight.nbytes());
    }
    out.close();
}

void TestCheckpoint(const fs::path& path) {
    const GPTConfig config{258, 6, 8, 2, 2};
    constexpr std::uint32_t seed = 7;
    GPT model(config, Device::kCPU, seed);
    NogradNode no_grad;
    CheckV1Parameters(model, seed);

    Tensor final_scale = model.parameters().back();
    final_scale.fill_(0.5f);
    const BPETokenizer tokenizer("dca\n", 258);
    WriteLegacyFixture(path, model, tokenizer);
    auto restored = LoadCheckpoint(path, kLoadDevice);
    CheckModuleTraversal(*restored.model);
    const auto loaded = ModelDimensions(restored.model->config());
    Check(loaded.vocab_size == config.vocab_size &&
              loaded.context_length == config.context_length &&
              loaded.channels == config.channels && loaded.heads == config.heads &&
              loaded.layers == config.layers,
          "Checkpoint model configuration");
    Check(restored.tokenizer->encode("dca") == tokenizer.encode("dca"), "Checkpoint vocabulary");

    const auto weights = model.parameters();
    const auto loaded_weights = restored.model->parameters();
    Check(loaded_weights.size() == weights.size(), "Checkpoint parameter count");
    for (std::size_t i = 0; i < weights.size(); ++i) {
        Check(loaded_weights[i].device() == kLoadDevice, "Checkpoint parameter is on the wrong device");
        CheckTensor(loaded_weights[i].to(Device::kCPU), weights[i], "Checkpoint parameter data or metadata");
    }

    const std::string text = "\ndca";
    const auto ids = tokenizer.encode(text);
    Check(restored.tokenizer->encode(text) == ids && restored.tokenizer->decode(ids) == text,
          "Checkpoint token IDs");
    const Tensor prompt(ids.data(), {static_cast<int>(ids.size())}, Dtype::kInt32);
    const Tensor logits = (*restored.model)(prompt.to(kLoadDevice));
    const Tensor reference = model(prompt);
    Check(logits.device() == kLoadDevice, "Checkpoint logits are on the wrong device");
    if (kLoadDevice == Device::kCPU) {
        CheckTensor(logits, reference, "Checkpoint logits");
    } else {
        const Tensor host = logits.to(Device::kCPU);
        Check(host.shape() == reference.shape() && host.dtype() == Dtype::kFloat32, "CUDA logits metadata");
        const auto* actual = static_cast<const float*>(host.data_ptr());
        const auto* expected = static_cast<const float*>(reference.data_ptr());
        for (std::size_t i = 0; i < reference.numel(); ++i) {
            Check(std::abs(actual[i] - expected[i]) <= 1e-5f + 1e-4f * std::abs(expected[i]),
                  "CUDA checkpoint logits differ from CPU");
        }
    }

    CheckNamedCheckpoint(path.parent_path() / "named", model, tokenizer);
    fs::resize_file(path, fs::file_size(path) - 1);
    bool rejected = false;
    try {
        (void)LoadCheckpoint(path, kLoadDevice);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    Check(rejected, "Loader accepted a truncated checkpoint");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;

    fs::path directory;
    bool owns_directory = false;
    int result = 0;
    try {
#ifdef GPT_CHECKPOINT_TEST_CUDA
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const char* prefix = kLoadDevice == Device::kCUDA ? "mini-infer-gpt-cuda-" : "mini-infer-gpt-cpu-";
        directory = fs::temp_directory_path() / (prefix + std::to_string(stamp));
        owns_directory = fs::create_directory(directory);
        Check(owns_directory, "Checkpoint test directory already exists");
        TestCheckpoint(directory / "model.bin");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }

    if (owns_directory) {
        std::error_code error;
        fs::remove_all(directory / "named", error);
        fs::remove(directory / "model.bin", error);
        fs::remove(directory, error);
    }
    return result;
}
