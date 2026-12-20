#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>
#include <nlohmann/json_fwd.hpp>

#include "mini_infer/core/tensor/dtype.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct ModelConfig {
    virtual ~ModelConfig() = default;

    std::string_view model_type;
    std::filesystem::path model_dir; // 加载时记录，不写入 checkpoint。
    Dtype dtype = Dtype::kFloat32;
    std::vector<std::int32_t> eos_token_ids;
    int vocab_size;
    int context_length;
    int channels;
    int heads;
    int layers;

    virtual void validate() const;
    // 单层中每个 token 的 K 向量宽度，V 的宽度相同。
    virtual int kv_width() const = 0;
    virtual nlohmann::json to_json() const = 0;

protected:
    explicit ModelConfig(std::string_view type, int vocab_size = 0, int context_length = 0,
                         int channels = 0, int heads = 0, int layers = 0);
    static Dtype parse_dtype(std::string_view name) noexcept;
};

std::unique_ptr<ModelConfig> LoadModelConfig(const YAML::Node& model_spec, const std::filesystem::path& yaml_path);
std::unique_ptr<ModelConfig> LoadModelConfig(const std::filesystem::path& path);
void SaveModelConfig(const std::filesystem::path& path, const ModelConfig& config);

} // namespace mtensor
