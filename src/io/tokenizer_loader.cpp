#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

#include "mini_infer/io/tokenizer_loader.h"
#include "mini_infer/tokenizer/gpt2_tokenizer.h"

namespace mtensor {

std::unique_ptr<Tokenizer> LoadTokenizer(const std::filesystem::path& dir) {
    const auto path = dir.filename() == "tokenizer_config.json" ? dir : dir / "tokenizer_config.json";
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open tokenizer config: " + path.string());
    const auto config = nlohmann::json::parse(input);
    const auto type = config.at("tokenizer_class").get<std::string>();
    if (type != "GPT2Tokenizer" && type != "GPT2TokenizerFast") throw std::runtime_error("Unsupported tokenizer: " + type);

    const auto tokenizer_path = path.parent_path() / "tokenizer.json";
    std::ifstream tokenizer(tokenizer_path, std::ios::binary);
    if (!tokenizer) throw std::runtime_error("Cannot open GPT2 tokenizer: " + tokenizer_path.string());
    return std::make_unique<GPT2Tokenizer>(config, nlohmann::json::parse(tokenizer));
}

} // namespace mtensor
