#include <algorithm>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include "gpt_cli.h"
#include "gpt_generate.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/io/tokenizer_loader.h"

int main(int argc, char** argv) {
    using namespace mtensor;
    try {
        const auto config_path = ConfigPath(argc, argv);
        const auto root = ReadYamlConfig(config_path);
        const auto base = ReadBaseModel(root);
        const auto model_dir = ReadPath(base, "model_dir", config_path);
        const auto inference = ReadInference(root);
        const auto initial_prompt = root["prompt"].as<std::string>("");
        auto model = LoadModel(model_dir, inference.device);
        const auto tokenizer_path = base["tokenizer_dir"] ? ReadPath(base, "tokenizer_dir", config_path) : model_dir;
        auto tokenizer = LoadTokenizer(tokenizer_path);
        if (tokenizer->vocab_size() != GetCommonModelConfig(model->config()).vocab_size) {
            throw std::invalid_argument("Tokenizer vocabulary differs from model config");
        }
        auto& lm = dynamic_cast<CausalLM&>(*model);
        std::mt19937 rng(1338);
        if (!initial_prompt.empty()) {
            const auto generated = GenerateGPT(lm, *tokenizer, initial_prompt, inference, rng);
            if (!generated) return 1;
            std::cout << *generated << '\n';
            return 0;
        }

        const auto context = std::min(inference.max_seq_len, static_cast<std::size_t>(GetCommonModelConfig(lm.config()).context_length));
        std::string history;
        std::cout << "Enter an English prompt. Type /quit to exit.\n";
        for (std::string prompt; std::cout << "> " && std::getline(std::cin, prompt);) {
            if (prompt == "/quit") break;
            if (prompt.empty()) continue;
            try {
                const std::string input = history + prompt;
                const auto generated = GenerateGPT(lm, *tokenizer, input, inference, rng);
                if (!generated) continue;
                history = input + *generated;
                const auto ids = tokenizer->encode(history);
                if (ids.size() > context) {
                    history = tokenizer->decode({ids.end() - context, ids.end()});
                }
                std::cout << *generated << '\n';
            } catch (const std::invalid_argument& error) {
                std::cerr << error.what() << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "GPT generation failed: " << error.what() << '\n';
        return 1;
    }
}
