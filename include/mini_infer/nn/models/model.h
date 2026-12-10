#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Model : public Module {
public:
    virtual ModelConfig config() const = 0;
    // 从 safetensors 文件更新已有参数，不读取配置或重建模型。
    void load_weights(const std::filesystem::path& path);
    void save(const std::filesystem::path& directory) const;

protected:
    using Module::Module;
};

class CausalLM : public Model {
public:
    using Model::forward;

    // 增量前向，返回本轮输入 token 各自对应的 logits。
    virtual Tensor forward(const ModelInput& input) = 0;

protected:
    using Model::Model;
};

} // namespace mtensor
