#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include <picosha2.h>

#include "mini_infer/io/checkpoint.h"
#include "io/legacy_checkpoint.h"
#include "mini_infer/core/autograd/autograd.h"

namespace mtensor {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

// 文件名带同一代编号；只有替换 config/manifest.json 后，这一代才对读者可见。
struct Files {
    explicit Files(std::uint64_t generation) {
        const auto id = std::to_string(generation);
        weights = "model/weights-" + id + ".bin";
        config = "config/model-" + id + ".json";
        suffix = "-" + id;
    }
    std::string weights, config, suffix;

    bool owns_tokenizer_file(const fs::path& path) const {
        const auto stem = path.stem().string();
        return path.parent_path() == "tokenizer" && stem.size() >= suffix.size() &&
               stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0;
    }
};

const fs::path kManifest = fs::path("config") / "manifest.json";

Json ReadJson(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open " + path.string());
    return Json::parse(input);
}

Json EncodeModelConfig(const ModelConfig& config) {
    const auto encode_gpt = [](const GPTConfig& value) -> Json {
        value.validate();
        return {
            {"model_type", GPTConfig::kModelType},
            {"vocab_size", value.vocab_size},
            {"context_length", value.context_length},
            {"channels", value.channels},
            {"heads", value.heads},
            {"layers", value.layers},
        };
    };

    return std::visit(encode_gpt, config);
}

ModelConfig ParseModelConfig(const Json& fields) {
    const auto type = fields.at("model_type").get<std::string>();
    if (type != GPTConfig::kModelType) throw std::invalid_argument("Unsupported model: " + type);
    // JSON 数值转 int 时可能截断，先按维度的取值范围检查。
    const auto dimension = [&](const char* name) {
        const auto& value = fields.at(name);
        if (!value.is_number_integer() || value <= 0 || value > std::numeric_limits<int>::max()) {
            throw std::invalid_argument(std::string("Invalid model dimension: ") + name);
        }
        return value.get<int>();
    };
    GPTConfig config{dimension("vocab_size"), dimension("context_length"), dimension("channels"),
                     dimension("heads"), dimension("layers")};
    config.validate();
    return config;
}

Json ReadManifest(const fs::path& path) {
    auto manifest = ReadJson(path);
    const auto& version = manifest.at("version");
    if (version != 2 && version != 3) throw std::runtime_error("Unsupported checkpoint version");
    return manifest;
}

std::string Version2Index(std::uint64_t generation) {
    return "model/index-" + std::to_string(generation) + ".json";
}

void WriteJson(const fs::path& path, const Json& value) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary);
    output << value.dump(2) << '\n';
    output.close();
}

std::string Sha256(std::istream& input) {
    picosha2::hash256_one_by_one hash;
    std::array<unsigned char, 65536> buffer;
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        hash.process(buffer.begin(), buffer.begin() + input.gcount());
    }
    if (!input.eof() || input.bad()) throw std::runtime_error("Cannot read checkpoint data");
    hash.finish();
    return picosha2::get_hash_hex_string(hash);
}

std::ifstream VerifiedInput(const fs::path& directory, const std::string& name, const Json& hashes) {
    std::ifstream input(directory / name, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open " + name);
    if (Sha256(input) != hashes.at(name)) throw std::runtime_error("SHA-256 mismatch: " + name);
    input.clear();
    input.seekg(0);
    return input;
}

std::string OldWeights(const Json& config) {
    const auto& checkpoint = config.at("checkpoint");
    if (checkpoint.at("version") != 1) throw std::runtime_error("Unsupported checkpoint version");
    return "weights-" + std::to_string(checkpoint.at("generation").get<std::uint64_t>()) + ".bin";
}

void WriteWeights(const fs::path& path, const Model& model, Json& parameters) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary);

    NogradNode no_grad;
    for (const auto& [name, parameter] : model.named_parameters()) {
        const Tensor host = parameter.to(Device::kCPU).contiguous();
        parameters.push_back({{"name", name}, {"shape", host.shape().to_vector()}, {"dtype", dtype_info(host.dtype()).name()}});
        output.write(static_cast<const char*>(host.data_ptr()), host.nbytes());
    }
    output.close();
}

Checkpoint RestoreModel(const Json& fields, std::unique_ptr<Tokenizer> tokenizer,
                        std::istream& weights, const ModelConfig* expected, Device device) {
    auto config = ParseModelConfig(fields);
    if (expected && EncodeModelConfig(*expected) != EncodeModelConfig(config)) {
        throw std::invalid_argument("Checkpoint config differs from the requested config");
    }
    if (tokenizer->vocab_size() != GetCommonModelConfig(config).vocab_size) {
        throw std::runtime_error("Checkpoint tokenizer vocabulary differs from model config");
    }

    NogradNode no_grad;
    auto model = CreateModel(config, device);
    const auto parameters = model->named_parameters();
    std::map<std::string, Tensor> remaining(parameters.begin(), parameters.end());
    std::vector<char> buffer;
    for (const auto& entry : fields.at("parameters")) {
        const auto name = entry.at("name").get<std::string>();
        const auto it = remaining.find(name);
        if (it == remaining.end()) throw std::runtime_error("Unexpected checkpoint parameter: " + name);
        Tensor& parameter = it->second;
        if (entry.at("shape") != parameter.shape().to_vector() ||
            entry.at("dtype") != dtype_info(parameter.dtype()).name()) {
            throw std::runtime_error("Checkpoint shape or dtype mismatch: " + name);
        }
        buffer.resize(parameter.nbytes());
        if (!weights.read(buffer.data(), buffer.size())) throw std::runtime_error("Truncated parameter: " + name);
        parameter.copy_(Tensor(buffer.data(), parameter.shape(), parameter.dtype(), device));
        remaining.erase(it);
    }
    if (!remaining.empty()) throw std::runtime_error("Missing checkpoint parameter: " + remaining.begin()->first);
    if (weights.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("Extra checkpoint weights");
    return {std::move(model), std::move(tokenizer)};
}

Checkpoint ReadCheckpoint(const fs::path& directory, const ModelConfig* expected, Device device) {
    const auto manifest_path = directory / kManifest;
    for (;;) {
        if (!fs::exists(manifest_path)) {
            // 第一版目录把分词规则和参数索引内嵌在根目录的 config.json 中。
            try {
                auto fields = ReadJson(directory / "config.json");
                std::ifstream weights(directory / OldWeights(fields), std::ios::binary);
                if (!weights) throw std::runtime_error("Cannot open legacy checkpoint weights");
                auto& checkpoint = fields.at("checkpoint");
                fields["parameters"] = std::move(checkpoint.at("parameters"));
                return RestoreModel(fields, ReadLegacyTokenizer(checkpoint), weights, expected, device);
            } catch (const std::exception&) {
                if (fs::exists(manifest_path)) continue;
                throw;
            }
        }
        const auto manifest = ReadManifest(manifest_path);
        const auto generation = manifest.at("generation").get<std::uint64_t>();
        const Files files(generation);
        const auto& hashes = manifest.at("sha256");
        try {
            auto config = Json::parse(VerifiedInput(directory, files.config, hashes));
            if (manifest.at("version") == 2) {
                config["parameters"] = Json::parse(VerifiedInput(directory, Version2Index(generation), hashes));
            }
            auto tokenizer = Tokenizer::load([&](const fs::path& file) {
                return VerifiedInput(directory, "tokenizer/" + file.generic_string(), hashes);
            },
                                             files.suffix);
            auto weights = VerifiedInput(directory, files.weights, hashes);
            return RestoreModel(config, std::move(tokenizer), weights, expected, device);
        } catch (const std::exception&) {
            // 若保存端刚刚发布并清理了旧文件，改读新一代。
            if (ReadJson(manifest_path).at("generation") != generation) continue;
            throw;
        }
    }
}

} // namespace

ModelConfig LoadModelConfig(const fs::path& path) {
    return ParseModelConfig(ReadJson(path));
}

void SaveCheckpoint(const fs::path& directory, const Model& model,
                    const Tokenizer& tokenizer) {
    const auto config = model.config();
    auto fields = EncodeModelConfig(config);
    if (tokenizer.vocab_size() != GetCommonModelConfig(config).vocab_size) {
        throw std::invalid_argument("Checkpoint tokenizer vocabulary differs from model config");
    }

    fs::create_directories(directory);
    const auto staging = directory / ".saving";
    if (!fs::create_directory(staging)) throw std::runtime_error("Checkpoint save already in progress");
    std::vector<fs::path> previous;
    std::vector<fs::path> installed;
    try {
        if (fs::exists(directory / kManifest)) {
            const auto old = ReadManifest(directory / kManifest);
            const auto generation = old.at("generation").get<std::uint64_t>();
            const Files files(generation);
            previous.push_back(directory / files.weights);
            previous.push_back(directory / files.config);
            for (const auto& item : old.at("sha256").items()) {
                const fs::path path = item.key();
                if (files.owns_tokenizer_file(path)) previous.push_back(directory / path);
            }
            if (old.at("version") == 2) previous.push_back(directory / Version2Index(generation));
        } else if (fs::exists(directory / "config.json")) {
            previous.push_back(directory / OldWeights(ReadJson(directory / "config.json")));
            previous.push_back(directory / "config.json");
        }

        const auto generation = std::chrono::steady_clock::now().time_since_epoch().count();
        const Files files(generation);
        for (const auto* part : {"model", "tokenizer", "config"}) {
            fs::create_directories(directory / part);
            fs::create_directory(staging / part);
        }
        fields["parameters"] = Json::array();
        WriteWeights(staging / files.weights, model, fields.at("parameters"));
        WriteJson(staging / files.config, fields);
        std::vector<std::string> names{files.weights, files.config};
        for (const auto& file : tokenizer.save(staging / "tokenizer", files.suffix)) {
            const auto path = fs::path("tokenizer") / file;
            if (!files.owns_tokenizer_file(path)) {
                throw std::invalid_argument("Expected a tokenizer filename with the checkpoint suffix");
            }
            names.push_back(path.generic_string());
        }

        Json hashes = Json::object();
        for (const auto& name : names) {
            std::ifstream input(staging / name, std::ios::binary);
            hashes[name] = Sha256(input);
            input.close();
            const auto target = directory / name;
            if (fs::exists(target)) throw std::runtime_error("Checkpoint file already exists: " + name);
            installed.push_back(target);
            fs::rename(staging / name, target);
        }
        WriteJson(staging / kManifest, {{"version", 3}, {"generation", generation}, {"sha256", hashes}});
        fs::rename(staging / kManifest, directory / kManifest);
    } catch (...) {
        std::error_code ignored;
        for (const auto& path : installed) fs::remove(path, ignored);
        fs::remove_all(staging, ignored);
        throw;
    }
    std::error_code ignored;
    for (const auto& path : previous) fs::remove(path, ignored);
    fs::remove_all(staging);
}

Checkpoint LoadCheckpoint(const fs::path& path, Device device) {
    if (fs::is_regular_file(path)) return LoadLegacyCheckpoint(path, device);
    return ReadCheckpoint(path, nullptr, device);
}

Checkpoint LoadCheckpoint(const ModelConfig& expected, const fs::path& directory, Device device) {
    return ReadCheckpoint(directory, &expected, device);
}

} // namespace mtensor
