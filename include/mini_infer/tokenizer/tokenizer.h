#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace mtensor {

class Tokenizer {
public:
    using TokenId = std::int32_t;
    virtual ~Tokenizer() = default;
    virtual int vocab_size() const = 0;
    virtual std::vector<TokenId> encode(std::string_view text) const = 0;
    virtual std::string decode(const std::vector<TokenId>& ids) const = 0;

    virtual void save(const std::filesystem::path& directory) const = 0;
};

}  // namespace mtensor
