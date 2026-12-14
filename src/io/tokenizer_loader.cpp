#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

#include "mini_infer/io/tokenizer_loader.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"
#include "mini_infer/tokenizer/gpt2_tokenizer.h"

namespace mtensor {
namespace {

std::unique_ptr<Tokenizer> DispatchTokenizer(const nlohmann::json& config, const std::filesystem::path& directory) {
    const auto type = config.at("tokenizer_class").get<std::string>();
    if (type == "GPT2Tokenizer" || type == "GPT2TokenizerFast") {
        const auto path = directory / "tokenizer.json";
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open GPT2 tokenizer: " + path.string());
        return std::make_unique<GPT2Tokenizer>(config, nlohmann::json::parse(input));
    }
    if (type == "MiniInferBPE") {
        if (config.at("pre_tokenizer") != "ascii_whitespace_runs") throw std::runtime_error("Unsupported BPE pre-tokenizer");
        return std::make_unique<BPETokenizer>(config.at("merges").get<std::vector<BPETokenizer::Merge>>());
    }
    if (type == "MiniInferByte") {
        const auto& bytes = config.at("vocabulary");
        if (!bytes.is_array()) throw std::runtime_error("Expected a byte vocabulary array");
        std::string vocabulary;
        int last = -1;
        for (const auto& byte : bytes) {
            if (!byte.is_number_integer() || byte < 0 || byte > 255 || byte.get<int>() <= last) {
                throw std::runtime_error("Invalid byte tokenizer vocabulary");
            }
            last = byte.get<int>();
            vocabulary.push_back(static_cast<char>(last));
        }
        return std::make_unique<ByteTokenizer>(vocabulary);
    }
    throw std::runtime_error("Unsupported tokenizer: " + type);
}

} // namespace

std::unique_ptr<Tokenizer> LoadTokenizer(const std::filesystem::path& dir) {
    const auto path = dir.filename() == "tokenizer_config.json" ? dir : dir / "tokenizer_config.json";
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open tokenizer config: " + path.string());
    return DispatchTokenizer(nlohmann::json::parse(input), path.parent_path());
}

} // namespace mtensor
