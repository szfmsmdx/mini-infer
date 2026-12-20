#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

#include "mini_infer/io/tokenizer_loader.h"
#include "mini_infer/tokenizer/gpt2_tokenizer.h"

namespace {

using namespace mtensor;
using Json = nlohmann::json;
using Ids = std::vector<Tokenizer::TokenId>;
namespace fs = std::filesystem;

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// compare_chat_template.py 用相同的模型目录生成 Transformers 参考结果。
void CheckReference(const fs::path& model_dir) {
    const auto tokenizer = LoadTokenizer(model_dir);
    const auto cases = Json::parse(std::cin);
    Check(cases.is_array() && !cases.empty(), "Expected Transformers reference cases");
    for (const auto& sample : cases) {
        std::vector<ChatMessage> messages;
        for (const auto& message : sample.at("messages")) {
            messages.push_back({message.at("role").get<std::string>(), message.at("content").get<std::string>()});
        }
        const auto prompt = tokenizer->apply_chat_template(messages, sample.at("add_generation_prompt").get<bool>());
        const auto name = sample.at("name").get<std::string>();
        if (prompt != sample.at("text").get_ref<const std::string&>()) {
            throw std::runtime_error(name + ": chat text differs from Transformers");
        }
        if (tokenizer->encode(prompt) != sample.at("ids").get<Ids>()) {
            throw std::runtime_error(name + ": chat token IDs differ from Transformers");
        }
    }
}

void CheckChatTemplate(Json config, Json data, const fs::path& directory) {
    const std::vector<ChatMessage> messages{{"user", "中\n12"}, {"assistant", "a"}, {"user", "b"}};
    const auto check_unavailable = [&] {
        const GPT2Tokenizer tokenizer(config, data);
        Check(tokenizer.encode("a") == Ids{1}, "Raw encoding must work without a usable chat template");
        try {
            tokenizer.apply_chat_template(messages);
        } catch (const std::invalid_argument& error) {
            Check(std::string(error.what()).find(messages.front().content) == std::string::npos,
                  "Chat errors must not expose the message content");
            return;
        }
        throw std::runtime_error("Missing or unsupported chat template must be rejected");
    };
    check_unavailable();
    config["chat_template"] = Json::array({{{"name", "default"}, {"template", "a"}}});
    check_unavailable();
    config["chat_template"] = "{% unsupported %}";
    check_unavailable();
    config["chat_template"] = "{{ 1e9999 }}";
    check_unavailable();
    config["chat_template"] = "{{ raise_exception(messages[0]['content']) }}";
    check_unavailable();
    config["chat_template"] = "{{ bos_token }}";
    config["bos_token"] = Json::object();
    check_unavailable();

    // 小词表中缺少角色名用到的字母，直接给每个角色名分配一个 ID。
    data["added_tokens"].push_back({{"id", 22}, {"content", "user"}});
    data["added_tokens"].push_back({{"id", 23}, {"content", "assistant"}});
    data["added_tokens"].push_back({{"id", 24}, {"content", "system"}});
    config["bos_token"] = {{"content", "<|im_start|>"}};
    config["eos_token"] = "<|im_end|>";
    config["chat_template"] = R"({% for message in messages %})"
                              R"({% if loop.first and messages[0]['role'] != 'system' %})"
                              R"({{ bos_token + 'system\na' + eos_token }}{% endif %})"
                              R"({{ bos_token + message['role'] + '\n' + message['content'] + eos_token }})"
                              R"({% endfor %}{% if add_generation_prompt %}{{ bos_token + 'assistant\n' }}{% endif %})";
    const GPT2Tokenizer tokenizer(config, data);
    const std::string history = "<|im_start|>system\na<|im_end|>"
                                "<|im_start|>user\n中\n12<|im_end|>"
                                "<|im_start|>assistant\na<|im_end|>"
                                "<|im_start|>user\nb<|im_end|>";
    Check(tokenizer.apply_chat_template(messages, false) == history, "Render history without a generation prompt");
    Check(tokenizer.apply_chat_template({{"system", "b"}, {"user", "a"}}, false) ==
              "<|im_start|>system\nb<|im_end|><|im_start|>user\na<|im_end|>",
          "An explicit system message replaces the template default");
    tokenizer.save(directory);
    const auto restored = LoadTokenizer(directory);
    const auto prompt = restored->apply_chat_template(messages);
    Check(prompt == history + "<|im_start|>assistant\n", "Append exactly one generation prompt after reload");
    Check(restored->encode(prompt) == Ids{0, 24, 5, 1, 21, 0, 22, 5, 14, 15, 16, 5, 6, 7, 21,
                                          0, 23, 5, 1, 21, 0, 22, 5, 2, 21, 0, 23, 5},
          "Encode the rendered chat without duplicating special tokens");
}

void CheckGPT2(const fs::path& directory) {
    const auto config = Json::parse(R"({"tokenizer_class":"GPT2Tokenizer"})");
    auto data = Json::parse(R"({
        "normalizer":null, "post_processor":null,
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
        "decoder":{"type":"ByteLevel"},
        "added_tokens":[{"id":0,"content":"<|im_start|>"},{"id":21,"content":"<|im_end|>"}],
        "model":{"type":"BPE",
            "vocab":{"<|im_start|>":0,"a":1,"b":2,"c":3,"Ġ":4,"Ċ":5,"1":6,"2":7,
                     "ab":8,"bc":9,"Ġa":10,"12":11,"aa":12,"aaaa":13,
                     "ä":14,"¸":15,"Ń":16,"'":17,"s":18,"'s":19,"a'":20},
            "merges":["b c",["a","b"],"Ġ a","1 2","a a","aa aa","a '","' s"]
        }
    })");
    const GPT2Tokenizer tokenizer(config, data);
    Check(tokenizer.vocab_size() == 22, "Added tokens inside and outside the BPE vocabulary");
    Check(tokenizer.encode("abc") == Ids{1, 9}, "Merge rank is independent of vocabulary ID");
    Check(tokenizer.encode("aaaaa") == Ids{13, 1}, "Merge overlapping pairs left to right");
    Check(tokenizer.encode("  a\n12") == Ids{4, 10, 5, 11}, "Whitespace and grouped digits");
    Check(tokenizer.encode("a's") == Ids{1, 19}, "Contractions respect piece boundaries");
    Check(tokenizer.encode("中") == Ids{14, 15, 16} && tokenizer.decode({14, 15, 16}) == "中", "UTF-8 bytes");
    const GPT2Tokenizer prefixed(Json{{"add_prefix_space", true}}, data);
    Check(prefixed.encode("a") == Ids{10} && prefixed.encode(" a") == Ids{10}, "Apply prefix space exactly once");
    Check(prefixed.encode("a12b") == Ids{10, 11, 2}, "ByteLevel alone prefixes the input before splitting it");
    Check(tokenizer.encode("a<|im_start|><|im_end|>b") == Ids{1, 0, 21, 2}, "Recognize adjacent special tokens");

    data["pre_tokenizer"] = Json::parse(R"({"type":"Sequence","pretokenizers":[
        {"type":"Digits","individual_digits":true},{"type":"ByteLevel","add_prefix_space":false}]})");
    const GPT2Tokenizer smollm(config, data);
    smollm.save(directory);
    const auto restored = LoadTokenizer(directory);
    const auto prompt = "<|im_start|>a\n12<|im_end|>";
    const Ids expected{0, 1, 5, 6, 7, 21};
    Check(restored->encode(prompt) == expected && restored->decode(expected) == prompt, "SmolLM special tokens and digits");
    Check(restored->encode("").empty() && restored->decode({}).empty(), "Empty input");
    // Fast 和慢版本读取相同的 ByteLevel 配置，保持特殊 token ID。
    CheckChatTemplate(Json{{"tokenizer_class", "GPT2TokenizerFast"}}, data, directory);

    auto with_prefix = data;
    with_prefix["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = true;
    const GPT2Tokenizer prefixed_digits(config, with_prefix);
    Check(prefixed_digits.encode("a1b") == Ids{10, 4, 6, 4, 2}, "Prefix each segment produced by Digits");
    Check(prefixed_digits.encode("12 a") == Ids{4, 6, 4, 7, 10}, "Prefix adjacent digits separately without doubling an existing space");

    bool rejected = false;
    try {
        restored->encode("z");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Check(rejected, "Unknown bytes must not silently disappear");

    auto invalid = data;
    invalid["model"]["merges"].push_back("b c");
    rejected = false;
    try {
        GPT2Tokenizer duplicate(config, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Check(rejected, "Duplicate merge ranks must be rejected");

    invalid = data;
    invalid["pre_tokenizer"]["pretokenizers"][0]["individual_digits"] = false;
    rejected = false;
    try {
        GPT2Tokenizer unsupported(config, invalid);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Check(rejected, "Unexpected digit splitting rules must be rejected");
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc == 3 && std::string(argv[1]) == "--check-chat") {
        try {
            CheckReference(argv[2]);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = fs::temp_directory_path() / ("mini-infer-gpt2-" + std::to_string(stamp));
    if (!fs::create_directory(directory)) return 1;
    int result = 0;
    try {
        CheckGPT2(directory);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    fs::remove_all(directory);
    return result;
}
