#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <nlohmann/json_fwd.hpp>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// Hugging Face tokenizer.json 中的 GPT-2 ByteLevel BPE，保留模型原有的 token ID。
class GPT2Tokenizer final : public Tokenizer {
public:
    GPT2Tokenizer(const nlohmann::json& config, const nlohmann::json& tokenizer);

    int vocab_size() const override;
    std::vector<TokenId> encode(std::string_view text) const override;
    std::string decode(const std::vector<TokenId>& ids) const override;
    void save(const std::filesystem::path& directory) const override;

private:
    struct Merge {
        std::size_t rank;
        TokenId id;
    };

    bool split_digits_ = false;
    bool add_prefix_space_ = false;
    std::array<TokenId, 256> byte_ids_;
    std::vector<std::string> vocabulary_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<TokenId> added_tokens_;
    std::string config_json_;
    std::string tokenizer_json_;
};

} // namespace mtensor
