#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "mini_infer/config/inference_config/load_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class BufferManager;
class Linear;

class Model : public Module {
public:
    // 模型持有配置，返回的只读引用随 to_() 同步反映当前精度。
    const ModelConfig& config() const noexcept { return *config_; }

    using Module::to_;
    Model& to_(Dtype dtype) override;
    Model& to_(Device device, Dtype dtype) override;

    // 从 safetensors 文件更新已有参数，不读取配置或重建模型。
    // 按本次 load_config 选择布局。默认恢复普通布局，开启打包时仅用于推理。
    void load_weights(const std::filesystem::path& path, const LoadConfig& load_config = {});
    void save(const std::filesystem::path& directory) const;

protected:
    Model(std::string name, std::unique_ptr<ModelConfig> config);

    // 加载时只对无偏置 Linear 查询：模型的前向路径能否读取该层的打包权重。
    virtual bool supports_packed_weight(const Linear&) const { return false; }

private:
    void save_weights(const std::filesystem::path& path) const;

    std::unique_ptr<ModelConfig> config_;
};

class CausalLM : public Model {
public:
    // Worker 在加载权重后、试跑前调用。未接入的模型沿用普通前向。
    virtual void prepare_buffers(BufferManager&, int /*max_tokens*/) {}

    // last_only 为 true 时每条序列只返回末行 [batch_size, vocab_size]，否则返回 [total_tokens, vocab_size]。
    // 仅在 NoGradGuard 下可传入独立、连续的 logits_out，按其精度直接写回并返回同一视图。
    virtual Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out = nullptr) = 0;

protected:
    using Model::Model;
    // Embedding 反向需要独立的 ID 快照；推理时可直接借用同设备的 ID。
    Tensor prepare_input_ids(const ModelInput& input, Device device) const;

    // 每条请求取一行。仅在 NoGradGuard 下可提供独立的 last_rows_buffer。
    // 单请求或每条请求恰有一行时直接借用 packed。其他批次写入缓冲区前 batch_size 行，未提供时用 stack。
    static Tensor last_token_rows(const Tensor& packed, const ModelInput& input, Tensor* last_rows_buffer = nullptr);
};

} // namespace mtensor
