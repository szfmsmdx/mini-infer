#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>

#include "mini_infer/core/tensor/device.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_output.h"
#include "mini_infer/nn/models/model.h"

namespace mtensor {

std::size_t ComputeKVCacheBudget(std::size_t available_bytes, std::size_t peak_bytes, double kv_cache_ratio);

class Worker {
public:
    Worker(const std::filesystem::path& model_path, int max_batch_size, Device device);
    const CommonModelConfig& model_config() const noexcept { return model_config_; }

    // 在单轮输入预算内按最大上下文试跑，返回额外内存峰值（字节），不分配 KV 块。
    std::size_t profile_run(std::size_t max_seq_len, std::size_t block_size,
                            std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max());
    // 试跑并清理缓存后，按本设备的可用内存计算 KV 预算（字节）。
    std::size_t compute_kv_cache_budget(std::size_t max_seq_len, std::size_t block_size, double kv_cache_ratio,
                                        std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max());

    // 执行非空批次。有采样时读回 token；无采样时 CUDA 工作可能仍在默认流上执行。
    // 后续使用同一 KV 块时，须与本轮访问保持执行顺序。
    // 第 i 项的 logits 是 logits_buffer_[i] 的视图，下轮执行时可能被覆盖。
    ModelOutput execute(const ModelInput& input);

private:
    std::unique_ptr<CausalLM> model_;
    CommonModelConfig model_config_;
    Device device_;
    Tensor logits_buffer_; // [max_batch_size, vocab_size]，每行存一条请求末位置的 logits。
};

} // namespace mtensor
