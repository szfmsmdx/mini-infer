#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <variant>
#include <vector>

#include "mini_infer/config/common_config.h"
#include "mini_infer/core/tensor/dtype.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct GPTConfig;
struct LlamaConfig;
using ModelConfig = std::variant<GPTConfig, LlamaConfig>;

struct CommonModelConfig : CommonConfig {
    CommonModelConfig(int vocab_size = 0, int context_length = 0, int channels = 0, int heads = 0, int layers = 0);

    std::string_view model_type;
    std::filesystem::path model_dir; // 加载 config.json 时记录，不写入 checkpoint。
    Dtype dtype = Dtype::kFloat32;
    int vocab_size;
    std::vector<std::int32_t> eos_token_ids;
    int context_length;
    int channels;
    int heads;
    int layers;
    int num_key_value_heads = 0;
    int head_dim = 0;

    static ModelConfig load_from_yaml(const YAML::Node& model_spec, const std::filesystem::path& yaml_path);
    static ModelConfig load_from_json(const std::filesystem::path& path);
    static Dtype parse_dtype(std::string_view name) noexcept;
    void validate() const override;
};

} // namespace mtensor
