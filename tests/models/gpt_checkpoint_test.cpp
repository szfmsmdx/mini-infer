#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include <picosha2.h>
#ifdef GPT_CHECKPOINT_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/inference/engine.h"
#include "mini_infer/io/checkpoint.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"
#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "inference/worker.h"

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
    const auto config = GetCommonModelConfig(model.config());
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
    Check(children.size() == static_cast<std::size_t>(GetCommonModelConfig(model.config()).layers) + 2,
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
    Check(parameters.size() == 8u * GetCommonModelConfig(model.config()).layers + 2u, "GPT recursive parameter count");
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

void ExpectError(const std::string& expected, const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& error) {
        if (error.what() == expected) return;
        throw;
    }
    throw std::runtime_error("Expected rejection: " + expected);
}

// 模拟 tokenizer 声明了一个未写出的文件。此时保存端已将新权重移入 model/。
class IncompleteTokenizer final : public Tokenizer {
public:
    explicit IncompleteTokenizer(const Tokenizer& source, fs::path extra_file = {})
        : source_(source), extra_file_(std::move(extra_file)) {}
    int vocab_size() const override { return source_.vocab_size(); }
    std::vector<TokenId> encode(std::string_view text) const override { return source_.encode(text); }
    std::string decode(const std::vector<TokenId>& ids) const override { return source_.decode(ids); }

    std::vector<fs::path> save(const fs::path& dir, std::string_view suffix) const override {
        auto files = source_.save(dir, suffix);
        files.push_back(extra_file_.empty() ? fs::path("missing" + std::string(suffix) + ".json") : extra_file_);
        return files;
    }

private:
    const Tokenizer& source_;
    fs::path extra_file_;
};

void CheckSaveRollback(const fs::path& directory, const GPT& model, const BPETokenizer& tokenizer) {
    const auto paths = [&] {
        std::set<fs::path> result;
        for (const auto& entry : fs::recursive_directory_iterator(directory)) result.insert(entry.path());
        return result;
    };
    const auto before = paths();
    ExpectError("Expected a tokenizer filename with the checkpoint suffix",
                [&] { SaveCheckpoint(directory, model, IncompleteTokenizer(tokenizer, "vocab.json")); });
    ExpectError("Cannot read checkpoint data", [&] { SaveCheckpoint(directory, model, IncompleteTokenizer(tokenizer)); });
    Check(before == paths(), "Failed save left staged files or changed the published generation");
    auto restored = LoadCheckpoint(directory, kLoadDevice);
    const auto loaded = restored.model->parameters();
    const auto expected = model.parameters();
    Check(loaded.size() == expected.size(), "Rollback parameter count");
    for (std::size_t i = 0; i < loaded.size(); ++i) {
        CheckTensor(loaded[i].to(Device::kCPU), expected[i], "Rollback changed published weights");
    }
}

void CheckOldDirectories(const fs::path& directory, const GPT& model, const BPETokenizer& tokenizer) {
    using Json = nlohmann::json;
    fs::create_directory(directory);
    const auto config = GetCommonModelConfig(model.config());
    Json fields = {{"model_type", GPTConfig::kModelType}, {"vocab_size", config.vocab_size}, {"context_length", config.context_length}, {"channels", config.channels}, {"heads", config.heads}, {"layers", config.layers}};
    Json index = Json::array();
    const std::string weights_name = "weights-1.bin";
    std::ofstream weights(directory / weights_name, std::ios::binary);
    weights.exceptions(std::ios::badbit | std::ios::failbit);
    for (const auto& [name, parameter] : model.named_parameters()) {
        index.push_back({{"name", name}, {"shape", parameter.shape().to_vector()}, {"dtype", "float32"}});
        weights.write(static_cast<const char*>(parameter.data_ptr()), parameter.nbytes());
    }
    weights.close();

    // v1 将参数表、BPE 合并规则内嵌在根目录的 config.json 中。
    fields["checkpoint"] = {{"version", 1}, {"generation", 1}, {"parameters", index}, {"bpe_merges", tokenizer.merges()}};
    std::ofstream(directory / "config.json") << fields;
    const auto verify = [&] {
        auto restored = LoadCheckpoint(directory, kLoadDevice);
        const auto ids = tokenizer.encode("dca");
        Check(restored.tokenizer->encode("dca") == ids, "Legacy directory lost BPE rules");
        const auto expected = model.named_parameters();
        const auto loaded = restored.model->named_parameters();
        Check(loaded.size() == expected.size(), "Legacy directory parameter count");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            Check(loaded[i].first == expected[i].first, "Legacy directory parameter name");
            CheckTensor(loaded[i].second.to(Device::kCPU), expected[i].second, "Legacy directory parameter data");
        }
    };
    verify();
    SaveCheckpoint(directory, model, tokenizer);
    Check(!fs::exists(directory / "config.json") && !fs::exists(directory / weights_name), "Obsolete v1 files remain");

    // 将参数表移到单独的索引，构造 v2 快照；重新保存时应清理这个旧索引。
    const auto manifest_path = directory / "config/manifest.json";
    auto manifest = Json::parse(std::ifstream(manifest_path));
    const auto id = std::to_string(manifest.at("generation").get<std::uint64_t>());
    const auto config_name = "config/model-" + id + ".json";
    const auto index_name = "model/index-" + id + ".json";
    fields.erase("checkpoint");
    const auto write_part = [&](const std::string& name, const Json& json) {
        const auto bytes = json.dump();
        std::ofstream(directory / name, std::ios::binary) << bytes;
        manifest["sha256"][name] = picosha2::hash256_hex_string(bytes);
    };
    const auto original_heads = fields.at("heads");
    fields["heads"] = 1.5;
    std::ofstream(directory / config_name) << fields;
    ExpectError("Invalid model dimension: heads", [&] { (void)LoadModelConfig(directory / config_name); });
    fields["heads"] = original_heads;
    write_part(config_name, fields);
    write_part(index_name, index);
    manifest["version"] = 2;
    std::ofstream(manifest_path) << manifest;
    verify();
    SaveCheckpoint(directory, model, tokenizer);
    Check(!fs::exists(directory / index_name), "Obsolete v2 index remains");
    verify();
}

void CheckOfflineBatch(const fs::path& config_path) {
    const std::vector<std::int32_t> a{2, 3};
    const std::vector<std::int32_t> b{7, 11, 13, 17, 19};
    const auto run_single = [&](const std::vector<std::int32_t>& prompt, int expected_steps) {
        auto engine = StartEngine(config_path);
        const auto id = engine.submit(prompt, 3);
        std::vector<std::int32_t> tokens;
        for (int i = 0; i < expected_steps; ++i) {
            const auto step = engine.step();
            Check(step.size() == 1 && step[0].req_id == id, "single-request Engine token ownership");
            tokens.push_back(step[0].token_id);
        }
        Check(!engine.has_unfinished_requests(), "single request stopped at the wrong length");
        return tokens;
    };
    const auto expected_a = run_single(a, 3);
    const auto expected_b = run_single(b, 1); // 上下文为 6，B 的 prompt 已占 5 个位置。

    auto engine = StartEngine(config_path);
    const auto a_id = engine.submit(a, 3);
    const auto first = engine.step();
    Check(first.size() == 1 && first[0].req_id == a_id && first[0].token_id == expected_a[0], "first A token");
    const auto b_id = engine.submit(b, 3);
    const auto mixed = engine.step(); // A decode 与 B prefill 在同一轮执行。
    Check(a_id != b_id && mixed.size() == 2, "both requests must run in the mixed step");
    Check(mixed[0].req_id == a_id && mixed[0].token_id == expected_a[1], "mixed decode differs from single A");
    Check(mixed[1].req_id == b_id && mixed[1].token_id == expected_b[0], "mixed prefill differs from single B");
    const auto last = engine.step();
    Check(last.size() == 1 && last[0].req_id == a_id && last[0].token_id == expected_a[2], "only A should remain");
    Check(!engine.has_unfinished_requests() && engine.step().empty(), "completed Engine must be idle");

    engine.submit({2}, 0);
    engine.submit({3}, 0);
    const auto waiting_id = engine.submit(a, 1);
    Check(engine.step().empty() && engine.has_unfinished_requests(), "a tokenless step can leave waiting work");
    const auto resumed = engine.step();
    Check(resumed.size() == 1 && resumed[0].req_id == waiting_id && resumed[0].token_id == expected_a[0] &&
              !engine.has_unfinished_requests(),
          "waiting request must finish after the tokenless batch");

    const auto active_id = engine.submit(a, 3);
    const auto started = engine.step();
    Check(started.size() == 1 && started[0].req_id == active_id, "request must be active before cancellation");
    const auto skipped_id = engine.submit(b, 1);
    const auto survivor_id = engine.submit(a, 1);
    engine.cancel(active_id);
    engine.cancel(skipped_id);
    engine.cancel(active_id);
    const auto survivor = engine.step();
    Check(survivor.size() == 1 && survivor[0].req_id == survivor_id && survivor[0].token_id == expected_a[0] &&
              !engine.has_unfinished_requests(),
          "only the uncancelled request should produce its expected token");

    for (const auto& prompt : std::vector<std::vector<std::int32_t>>{{}, {-1}, {258}, std::vector<std::int32_t>(7, 0)}) {
        bool rejected = false;
        try {
            engine.submit(prompt, 1);
        } catch (const std::logic_error&) {
            rejected = true;
        }
        Check(rejected && !engine.has_unfinished_requests(), "invalid prompt must be rejected before it enters the queue");
    }
}

void CheckNamedCheckpoint(const fs::path& directory, const GPT& model, const BPETokenizer& tokenizer) {
    SaveCheckpoint(directory, model, tokenizer);
    SaveCheckpoint(directory, model, tokenizer);
    // 配置与 checkpoint 不在同一目录，model_dir 应相对配置而非进程工作目录解析。
    const auto config_path = directory.parent_path() / "serve.yaml";
    // 让真实启动路径跑 profile，但将这个小模型的测试池控制在约 64 KiB。
    const double test_ratio = 65536.0 / static_cast<double>(AvailableDeviceMemoryBytes(kLoadDevice));
    std::ofstream(config_path) << "model_spec:\n  base_model:\n    model_dir: " << directory.filename().string()
                               << "\nsetting:\n  device: " << (kLoadDevice == Device::kCUDA ? "cuda" : "cpu")
                               << "\n  scheduler: {max_batch_size: 2}\n  generation: {max_new_token: 1}"
                               << "\n  block_manager: {block_size: 4, kv_cache_ratio: " << test_ratio << "}\n";
    CheckOfflineBatch(config_path);
    InferenceConfig tiny_budget;
    tiny_budget.device = kLoadDevice;
    tiny_budget.block_size = 4;
    tiny_budget.max_batch_size = 1;
    tiny_budget.kv_cache_ratio = std::numeric_limits<double>::min();
    ExpectError("KV cache budget must cover at least one block", [&] { Engine engine(directory, tiny_budget); });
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

    auto wrong_heads = std::get<GPTConfig>(config);
    wrong_heads.heads = 1;
    ExpectError("Checkpoint config differs from the requested config",
                [&] { (void)LoadCheckpoint(wrong_heads, directory, kLoadDevice); });
    CheckSaveRollback(directory, model, tokenizer);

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

    auto fields = nlohmann::json::parse(std::ifstream(directory / config_name));
    auto& first = fields.at("parameters").at(0);
    const auto first_name = first.at("name").get<std::string>();
    // 同步摘要，确保测试触发的是参数校验，而非文件完整性校验。
    for (const auto* key : {"shape", "dtype"}) {
        const auto old = first.at(key);
        if (std::string(key) == "shape")
            first[key] = {1};
        else
            first[key] = "float16";
        const auto changed = fields.dump();
        std::ofstream(directory / config_name, std::ios::binary) << changed;
        manifest["sha256"][config_name] = picosha2::hash256_hex_string(changed);
        std::ofstream(manifest_path) << manifest;
        ExpectError("Checkpoint shape or dtype mismatch: " + first_name,
                    [&] { (void)LoadCheckpoint(directory, kLoadDevice); });
        first[key] = old;
    }
    // 交换 Q/K 的索引后同步更新摘要，独立验证权重仍按参数名装载。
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
    const auto settings = standalone / "config.json";
    std::ofstream(settings) << R"({"type":"byte_bpe","pre_tokenizer":"unknown"})";
    ExpectError("Unsupported BPE pre-tokenizer", [&] { (void)Tokenizer::load(standalone); });
    std::ofstream(settings) << R"({"type":"byte","vocabulary":[0,255,255]})";
    ExpectError("Invalid byte tokenizer vocabulary", [&] { (void)Tokenizer::load(standalone); });
    std::ofstream(settings) << R"({"type":"unknown"})";
    ExpectError("Unsupported tokenizer: unknown", [&] { (void)Tokenizer::load(standalone); });
}

// MIGPT02 fixture: magic, five dimensions, ordered merge pairs, then raw CPU weights.
void WriteLegacyFixture(const fs::path& path, const GPT& model, const BPETokenizer& tokenizer) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("MIGPT02\n", 8);
    const auto config = GetCommonModelConfig(model.config());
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

void CheckWorkerExecute(Worker& worker, CausalLM& reference) {
    const auto& config = worker.model_config();
    constexpr std::size_t block_size = 4;
    const auto block_bytes = 2 * block_size * config.layers * config.channels * dtype_size(Dtype::kFloat32);
    BlockManager blocks(3 * AlignBlockSize(kLoadDevice, block_bytes), block_size, config.layers, config.channels,
                        Dtype::kFloat32, kLoadDevice);
    const std::int32_t a_ids[] = {2, 3, 5};
    const std::int32_t b_ids[] = {7, 11, 13, 17, 19};
    const ModelInputItem a(Tensor(a_ids, {3}, Dtype::kInt32, kLoadDevice), 0,
                           blocks.block_addresses(blocks.allocate_block(1).value(), 0), false, 42, false);
    const ModelInputItem b(Tensor(b_ids, {5}, Dtype::kInt32, kLoadDevice), 0,
                           blocks.block_addresses(blocks.allocate_block(2).value(), 0), false, 17, true);

    const auto batch = worker.execute(ModelInput({a, b}));
    Check(batch.batches.size() == 2 && batch.batches[0].req_id == 42 && batch.batches[1].req_id == 17,
          "Worker must preserve request IDs and input order");
    Check(!batch.batches[0].sample_token && batch.batches[1].sample_token.has_value(),
          "only the second request asked for a token");

    const auto check_last_row = [&](const ModelInputItem& input, const ModelOutputItem& output) {
        const Tensor single = reference.forward(ModelInput({input}));
        const Tensor expected = single[single.size(0) - 1].to(Device::kCPU);
        Check(output.logits.device() == kLoadDevice && output.logits.dtype() == Dtype::kFloat32 &&
                  output.logits.shape() == expected.shape(),
              "Worker must return one vocabulary row on its device");
        const Tensor actual = output.logits.to(Device::kCPU);
        const auto* scores = static_cast<const float*>(expected.data_ptr());
        const auto* values = static_cast<const float*>(actual.data_ptr());
        for (std::size_t i = 0; i < expected.numel(); ++i) {
            Check(std::abs(values[i] - scores[i]) <= 1e-5f + 1e-4f * std::abs(scores[i]),
                  "batched Worker logits differ from the last row of the single-request forward");
        }
        if (input.need_sample()) {
            const auto* best = std::max_element(scores, scores + expected.numel());
            Check(output.sample_token.value() == best - scores, "Worker returned the wrong greedy token");
        }
    };
    check_last_row(a, batch.batches[0]);
    check_last_row(b, batch.batches[1]);

    const auto no_sample = worker.execute(ModelInput({a}));
    Check(no_sample.batches.size() == 1 && no_sample.batches[0].req_id == 42 && !no_sample.batches[0].sample_token,
          "a batch without sampling must still return its request");
    Check(no_sample.batches[0].logits.data_ptr() == batch.batches[0].logits.data_ptr(),
          "successive Worker calls must reuse logits slot zero");
    check_last_row(a, no_sample.batches[0]);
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
    Worker worker(path, 2, kLoadDevice);
    Check(worker.model_config().vocab_size == config.vocab_size, "Worker uses the checkpoint vocabulary");
    // 块池尚未建立，试跑两条达到模型上下文上限的序列。
    const auto peak = worker.profile_run(config.context_length + 1, 4);
    Check(peak >= 2u * config.context_length * config.vocab_size * sizeof(float),
          "Worker prefill profile includes the logits allocation");
    auto restored = LoadCheckpoint(path, kLoadDevice);
    CheckWorkerExecute(worker, dynamic_cast<CausalLM&>(*restored.model));
    CheckModuleTraversal(*restored.model);
    const auto loaded = GetCommonModelConfig(restored.model->config());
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
    const auto prefill = [&](CausalLM& lm, Device device) {
        constexpr std::size_t block_size = 4;
        const auto page_count = (prompt.numel() - 1) / block_size + 1;
        const auto page_bytes = 2 * block_size * config.layers * config.channels * dtype_size(Dtype::kFloat32);
        BlockManager blocks(page_count * AlignBlockSize(device, page_bytes), block_size, config.layers,
                            config.channels, Dtype::kFloat32, device);
        const auto pages = blocks.allocate_block(page_count);
        Check(pages.has_value(), "allocate checkpoint prefill pages");
        return lm.forward(ModelInput({{prompt.to(device), 0, blocks.block_addresses(*pages, 0), false}}));
    };
    const Tensor logits = prefill(dynamic_cast<CausalLM&>(*restored.model), kLoadDevice);
    const Tensor reference = prefill(model, Device::kCPU);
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

    CheckOldDirectories(path.parent_path() / "old-directories", model, tokenizer);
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
        fs::remove_all(directory / "old-directories", error);
        fs::remove_all(directory / "named", error);
        fs::remove(directory / "model.bin", error);
        fs::remove(directory / "serve.yaml", error);
        fs::remove(directory, error);
    }
    return result;
}
