#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Model : public Module {
public:
    // 模型持有配置，返回的只读引用随 to_() 同步反映当前精度。
    const ModelConfig& config() const noexcept { return *config_; }

    using Module::to_;
    Model& to_(Dtype dtype) override;
    Model& to_(Device device, Dtype dtype) override;

    // 从 safetensors 文件更新已有参数，不读取配置或重建模型。
    void load_weights(const std::filesystem::path& path);
    void save(const std::filesystem::path& directory) const;

protected:
    Model(std::string name, std::unique_ptr<ModelConfig> config);

private:
    std::unique_ptr<ModelConfig> config_;
};

class CausalLM : public Model {
public:
    // last_only 为 true 时每条序列只返回末行 [batch_size, vocab_size]，否则返回 [total_tokens, vocab_size]。
    virtual Tensor forward(const ModelInput& input, bool last_only) = 0;

protected:
    using Model::Model;
    static Tensor last_token_rows(const Tensor& packed, const ModelInput& input);
};

} // namespace mtensor
