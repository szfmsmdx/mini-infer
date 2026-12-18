#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/inference/engine.h"
#include "mini_infer/io/tokenizer_loader.h"

int main(int argc, char** argv) {
    using namespace mtensor;
    if (argc < 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        std::cerr << "Usage: " << argv[0] << " --config <config.yaml> [prompt ...]\n";
        return 1;
    }
    try {
        const std::filesystem::path config_path(argv[2]);
        const auto root = ReadYamlConfig(config_path);
        const auto inference = LoadInferenceConfig(GetNode(root, "setting"));
        const auto model_spec = GetNode(root, "model_spec");
        const auto model = LoadModelConfig(model_spec, config_path);
        const auto base = GetNode(model_spec, "base_model");

        const auto common = GetCommonModelConfig(model);
        const auto tokenizer_dir = base["tokenizer_dir"] ? ReadPath(base, "tokenizer_dir", config_path) : common.model_dir;
        const auto tokenizer = LoadTokenizer(tokenizer_dir);
        if (tokenizer->vocab_size() != common.vocab_size) {
            throw std::invalid_argument("Tokenizer vocabulary differs from model config");
        }

        Engine engine(inference, model);
        std::vector<std::string_view> prompts(argv + 3, argv + argc);
        if (prompts.empty()) prompts = {"The capital of France is", "The largest planet in our solar system is"};

        struct Completion {
            std::string_view prompt;
            std::vector<Tokenizer::TokenId> tokens;
        };
        std::map<RequestId, Completion> completions;
        for (const auto prompt : prompts) {
            const auto result = engine.submit(tokenizer->encode(prompt), inference.max_new_token);
            if (!result.req_id) throw std::runtime_error(result.error_message);
            completions[*result.req_id].prompt = prompt;
        }

        while (engine.has_unfinished_requests()) {
            for (const auto& result : engine.step()) {
                if (result.status == RequestStatus::kError) throw std::runtime_error(result.error_message);
                // 中间的 prefill 分块没有 token，最后一轮可能仍有输出。
                if (!result.token_id) continue;
                auto& completion = completions.at(result.req_id.value());
                completion.tokens.push_back(*result.token_id);
            }
        }
        for (const auto& [id, completion] : completions) {
            std::cout << '[' << id << "] Prompt: " << completion.prompt << '\n'
                      << "Generated: " << tokenizer->decode(completion.tokens) << "\n\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "Offline inference failed: " << error.what() << '\n';
        return 1;
    }
}
