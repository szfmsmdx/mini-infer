#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <nlohmann/json_fwd.hpp>

namespace mtensor {

struct ChatMessage {
    std::string role;
    std::string content;
};

class Tokenizer {
public:
    using TokenId = std::int32_t;
    virtual ~Tokenizer() = default;
    virtual int vocab_size() const = 0;
    virtual std::vector<TokenId> encode(std::string_view text) const = 0;
    virtual std::string decode(const std::vector<TokenId>& ids) const = 0;

    // 按模型模板渲染完整历史。生成回复时让模板追加 assistant 起始标记。
    std::string apply_chat_template(const std::vector<ChatMessage>& messages, bool add_generation_prompt = true) const;

    virtual void save(const std::filesystem::path& directory) const = 0;

protected:
    Tokenizer() = default;
    explicit Tokenizer(const nlohmann::json& config);

private:
    struct ChatTemplate;
    std::shared_ptr<const ChatTemplate> chat_template_;
};

}  // namespace mtensor
