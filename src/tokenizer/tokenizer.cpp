#include <fstream>
#include <nlohmann/json.hpp>

#include "mini_infer/tokenizer/tokenizer.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"

namespace mtensor {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

void WriteConfig(const fs::path& dir, const Json& value) {
    fs::create_directories(dir);
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(dir / "tokenizer_config.json", std::ios::binary);
    output << value.dump() << '\n';
    output.close();
}

} // namespace

void BPETokenizer::save(const fs::path& dir) const {
    WriteConfig(dir, {{"tokenizer_class", "MiniInferBPE"}, {"pre_tokenizer", "ascii_whitespace_runs"}, {"merges", merges()}});
}

void ByteTokenizer::save(const fs::path& dir) const {
    WriteConfig(dir, {{"tokenizer_class", "MiniInferByte"},
                      {"vocabulary", std::vector<unsigned char>(vocabulary_.begin(), vocabulary_.end())}});
}

} // namespace mtensor
