#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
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
        const auto inference_config = LoadInferenceConfig(GetNode(root, "setting"));
        const auto model_spec = GetNode(root, "model_spec");
        const auto model_config = LoadModelConfig(model_spec, config_path);
        const auto base = GetNode(model_spec, "base_model");

        const auto tokenizer_dir = base["tokenizer_dir"] ? ReadPath(base, "tokenizer_dir", config_path) : model_config->model_dir;
        const auto tokenizer = LoadTokenizer(tokenizer_dir);
        if (tokenizer->vocab_size() != model_config->vocab_size) {
            throw std::invalid_argument("Tokenizer vocabulary differs from model config");
        }

        Engine engine(inference_config, *model_config);
        std::vector<std::string_view> prompts(argv + 3, argv + argc);
        if (prompts.empty()) prompts = {"The capital of France is", "The largest planet in our solar system is"};

        for (const auto prompt : prompts) {
            const auto result = engine.submit(tokenizer->encode(prompt), inference_config.max_new_token);
            if (!result.req_id) throw std::runtime_error(result.error_message);
        }

        const auto results = engine.run();
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            if (result.status == RequestStatus::kError) throw std::runtime_error(result.error_message);
            std::cout << '[' << result.req_id << "] Prompt: " << prompts[i] << '\n'
                      << "Generated: " << tokenizer->decode(result.token_ids) << "\n\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "Offline inference failed: " << error.what() << '\n';
        return 1;
    }
}
