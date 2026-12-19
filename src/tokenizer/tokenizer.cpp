#include <stdexcept>
#include <utility>
#include <minja/minja.hpp>
#include <nlohmann/json.hpp>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

struct Tokenizer::ChatTemplate {
    std::shared_ptr<const minja::TemplateNode> compiled;
    nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object();
};

Tokenizer::Tokenizer(const nlohmann::json& config) {
    const auto source = config.find("chat_template");
    if (source == config.end() || source->is_null()) return;

    // 模板配置或语法有误时保留原文编解码能力，等对话请求到来再报错。
    auto chat = std::make_shared<ChatTemplate>();
    try {
        const auto& text = source->get_ref<const std::string&>();
        for (const auto* key : {"bos_token", "eos_token"}) {
            const auto token = config.find(key);
            if (token == config.end() || token->is_null()) continue;
            // 特殊 token 可以是字符串，也可以是带 content 的 AddedToken。
            const auto& value = token->is_object() ? token->at("content") : *token;
            chat->special_tokens[key] = value.get_ref<const std::string&>();
        }
        // 与 Transformers 一致，去掉块标签的缩进和紧跟的换行。
        if (!text.empty()) chat->compiled = minja::Parser::parse(text, {true, true, false});
    } catch (const nlohmann::json::exception&) {
        // 模板或特殊 token 格式不支持，或模板数值超出解析范围。
    } catch (const std::runtime_error&) {
        // Minja 不支持该模板语法。
    }
    chat_template_ = std::move(chat);
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const {
    if (messages.empty()) throw std::invalid_argument("Expected a nonempty messages array");
    if (!chat_template_) throw std::invalid_argument("Tokenizer has no chat_template");
    if (!chat_template_->compiled) throw std::invalid_argument("Invalid or unsupported chat_template");

    // 模板由分词器持有，每个 HTTP 请求独立创建渲染上下文。
    auto history = minja::Value::array();
    for (const auto& message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw std::invalid_argument("Expected message role system, user or assistant");
        }
        auto item = minja::Value::object();
        item.set("role", message.role);
        item.set("content", message.content);
        history.push_back(item);
    }
    auto context = minja::Context::make(minja::Value(chat_template_->special_tokens));
    context->set("messages", history);
    context->set("add_generation_prompt", add_generation_prompt);
    try {
        return chat_template_->compiled->render(context);
    } catch (const std::runtime_error&) {
        // 渲染器的诊断可能含有消息正文，不写入 HTTP 响应和日志。
        throw std::invalid_argument("Cannot render chat_template for these messages");
    }
}

} // namespace mtensor
