#pragma once

#include <cstddef>
#include <memory>

#include "inference/buffer_manager.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_output.h"
#include "mini_infer/nn/models/model.h"

namespace mtensor {

std::size_t ComputeKVCacheBudget(std::size_t available_bytes, std::size_t peak_bytes, double kv_cache_ratio);

class Worker {
public:
    Worker(const InferenceConfig& inference_config, const ModelConfig& model_config);

    // 包含模型构造、权重加载和可选打包，不含推理缓冲区分配和 KV 试跑。
    double model_load_ms() const noexcept { return model_load_ms_; }
    // 在单轮输入预算内按最大上下文试跑，返回额外内存峰值（字节），不分配 KV 块。
    std::size_t profile_run();
    // 试跑并清理缓存后，按本设备的可用内存计算 KV 预算（字节）。
    std::size_t compute_kv_cache_budget();

    // 执行非空批次。有采样时读回 token；无采样时 CUDA 工作可能仍在默认流上执行。
    // 后续使用同一 KV 块时，须与本轮访问保持执行顺序。
    // 第 i 项的 logits 是 logits_buffer_[i] 的视图，下轮执行时可能被覆盖。
    ModelOutput execute(const ModelInput& input);

private:
    void compute_logits(const ModelInput& input);

    InferenceConfig inference_config_;
    SamplingConfig sampling_config_;
    BufferManager buffer_manager_;
    std::unique_ptr<CausalLM> model_;
    double model_load_ms_;
    int max_input_tokens_;
    Tensor input_ids_buffer_; // CUDA 推理按整批上传，只覆盖本轮有效的 token。
    Tensor logits_buffer_; // [max_batch_size, vocab_size]，每行存一条请求末位置的 logits。
};

} // namespace mtensor
