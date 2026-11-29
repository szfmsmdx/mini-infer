#pragma once

#include <filesystem>
#include <string_view>
#include <variant>

namespace mtensor {

struct CommonModelConfig {
    int vocab_size = 0;
    int context_length = 0;
    int channels = 0;
    int heads = 0;
    int layers = 0;

    void validate() const;
};

struct GPTConfig final : CommonModelConfig {
    static constexpr std::string_view kModelType = "mini_infer_gpt";

    GPTConfig(int vocab_size = 0, int context_length = 32, int channels = 48,
              int heads = 4, int layers = 2);
    void validate() const;
};

using ModelConfig = std::variant<GPTConfig>;

CommonModelConfig ModelDimensions(const ModelConfig& config);
ModelConfig LoadModelConfig(const std::filesystem::path& path);

} // namespace mtensor
