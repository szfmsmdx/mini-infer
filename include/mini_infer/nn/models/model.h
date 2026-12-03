#pragma once

#include <memory>

#include "mini_infer/config/model_config.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Model : public Module {
public:
    virtual ModelConfig config() const = 0;

protected:
    using Module::Module;
};

std::unique_ptr<Model> CreateModel(const ModelConfig& config, Device device);

class CausalLM : public Model {
public:
    using Model::forward;

    // 增量前向，返回本轮输入 token 各自对应的 logits。
    virtual Tensor forward(const ModelInput& input) = 0;

protected:
    using Model::Model;
};

} // namespace mtensor
