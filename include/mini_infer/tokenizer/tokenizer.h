#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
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

    // 返回相对 dir 的文件名。suffix 为空时也可以独立保存和加载。
    virtual std::vector<std::filesystem::path> save(const std::filesystem::path& dir,
                                                    std::string_view suffix = {}) const = 0;
    static std::unique_ptr<Tokenizer> load(const std::filesystem::path& dir, std::string_view suffix = {});

    // open 接收相对文件名，返回定位在开头的输入流；checkpoint 用它传入已校验的文件。
    using OpenFile = std::function<std::ifstream(const std::filesystem::path&)>;
    static std::unique_ptr<Tokenizer> load(const OpenFile& open, std::string_view suffix);
};

}  // namespace mtensor
