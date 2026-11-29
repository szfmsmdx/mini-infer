#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

#include "mini_infer/tokenizer/tokenizer.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"

namespace mtensor {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

fs::path FileName(std::string_view stem, std::string_view suffix) {
    if (suffix.find_first_of("/\\:") != std::string_view::npos) {
        throw std::invalid_argument("Tokenizer suffix must be part of a filename");
    }
    return std::string(stem) + std::string(suffix) + ".json";
}

void WriteJson(const fs::path& path, const Json& value) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary);
    output << value.dump(2) << '\n';
    output.close();
}

} // namespace

std::vector<fs::path> BPETokenizer::save(const fs::path& dir, std::string_view suffix) const {
    fs::create_directories(dir);
    const auto config = FileName("config", suffix);
    const auto rules = FileName("merges", suffix);
    WriteJson(dir / rules, merges());
    WriteJson(dir / config, {{"type", "byte_bpe"}, {"pre_tokenizer", "ascii_whitespace_runs"}});
    return {config, rules};
}

std::vector<fs::path> ByteTokenizer::save(const fs::path& dir, std::string_view suffix) const {
    fs::create_directories(dir);
    const auto config = FileName("config", suffix);
    // 原始字节可能不是合法 UTF-8，在 JSON 中按数值保存。
    const std::vector<unsigned char> bytes(vocabulary_.begin(), vocabulary_.end());
    WriteJson(dir / config, {{"type", "byte"}, {"vocabulary", bytes}});
    return {config};
}

std::unique_ptr<Tokenizer> Tokenizer::load(const OpenFile& open, std::string_view suffix) {
    const auto config = Json::parse(open(FileName("config", suffix)));
    const auto type = config.at("type").get<std::string>();
    if (type == "byte_bpe") {
        if (config.at("pre_tokenizer") != "ascii_whitespace_runs") {
            throw std::runtime_error("Unsupported BPE pre-tokenizer");
        }
        const auto rules = Json::parse(open(FileName("merges", suffix)));
        return std::make_unique<BPETokenizer>(rules.get<std::vector<BPETokenizer::Merge>>());
    }
    if (type == "byte") {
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

std::unique_ptr<Tokenizer> Tokenizer::load(const fs::path& dir, std::string_view suffix) {
    return load([&dir](const fs::path& file) {
        std::ifstream input(dir / file, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open tokenizer file: " + (dir / file).string());
        return input;
    },
                suffix);
}

}  // namespace mtensor
