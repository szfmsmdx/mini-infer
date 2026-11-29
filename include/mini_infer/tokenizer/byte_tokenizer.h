#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// 按语料中出现的字节建词表，token ID 按无符号字节值排序。
class ByteTokenizer final : public Tokenizer {
public:
    explicit ByteTokenizer(std::string_view corpus);

    int vocab_size() const override;
    const std::string& vocabulary() const;
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::string decode(const std::vector<std::int32_t>& ids) const override;

    std::vector<std::filesystem::path> save(const std::filesystem::path& dir,
                                            std::string_view suffix = {}) const override;

private:
    std::array<std::int32_t, 256> byte_to_id_;
    std::string vocabulary_;
};

} // namespace mtensor
