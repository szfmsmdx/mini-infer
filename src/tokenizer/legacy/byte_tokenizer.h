#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// 保留早期按语料字节建词表的实现，不参与库构建。
class ByteTokenizer final : public Tokenizer {
public:
    explicit ByteTokenizer(std::string_view corpus);

    int vocab_size() const override;
    const std::string& vocabulary() const;
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::string decode(const std::vector<std::int32_t>& ids) const override;

    void save(const std::filesystem::path& directory) const override;

private:
    std::array<std::int32_t, 256> byte_to_id_;
    std::string vocabulary_;
};

} // namespace mtensor
