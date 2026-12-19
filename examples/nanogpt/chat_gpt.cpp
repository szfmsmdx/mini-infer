#include <algorithm>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpt_cli.h"
#include "gpt_generate.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/io/tokenizer_loader.h"

int main(int argc, char** argv) {
    using namespace mtensor;
    try {
        const auto config_path = ConfigPath(argc, argv);
        const auto root = ReadYamlConfig(config_path);
        const auto model_spec = GetNode(root, "model_spec");
        const auto base = GetNode(model_spec, "base_model");
        const auto inference = LoadInferenceConfig(GetNode(root, "setting"));
        const auto model_config = LoadModelConfig(model_spec, config_path);
        const auto common_model_config = GetCommonModelConfig(model_config);
        const auto sampling_config = SamplingConfig::load_from_model(common_model_config);
        const auto initial_prompt = root["prompt"].as<std::string>("");
        const auto tokenizer_path = base["tokenizer_dir"] ? ReadPath(base, "tokenizer_dir", config_path)
                                                          : common_model_config.model_dir;
        auto tokenizer = LoadTokenizer(tokenizer_path);
        if (tokenizer->vocab_size() != common_model_config.vocab_size) {
            throw std::invalid_argument("Tokenizer vocabulary differs from model config");
        }
        auto model = LoadCausalLM(model_config, inference.device);
        std::mt19937 rng(1338);
        const auto context = std::min<std::size_t>(inference.max_seq_len, common_model_config.context_length);
        std::vector<ChatMessage> history;
        const auto reply = [&](const std::string& prompt) {
            auto messages = history;
            messages.push_back({"user", prompt});
            // 超出窗口时按完整轮次移除历史，避免截断角色标记。
            std::vector<Tokenizer::TokenId> tokens;
            for (;;) {
                tokens = tokenizer->encode(tokenizer->apply_chat_template(messages));
                if (tokens.size() <= context) break;
                if (messages.size() == 1) throw std::invalid_argument("Message exceeds the context limit");
                messages.erase(messages.begin(), messages.begin() + 2);
            }
            const auto generated = GenerateGPT(*model, *tokenizer, std::move(tokens), inference, sampling_config, rng);
            if (!generated) return false;
            messages.push_back({"assistant", *generated});
            history = std::move(messages);
            std::cout << *generated << '\n';
            return true;
        };
        if (!initial_prompt.empty()) return reply(initial_prompt) ? 0 : 1;

        std::cout << "Enter a message. Type /quit to exit.\n";
        for (std::string prompt; std::cout << "> " && std::getline(std::cin, prompt);) {
            if (prompt == "/quit") break;
            if (prompt.empty()) continue;
            try {
                reply(prompt);
            } catch (const std::invalid_argument& error) {
                std::cerr << error.what() << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Chat failed: " << error.what() << '\n';
        return 1;
    }
}
