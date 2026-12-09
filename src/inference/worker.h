#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

#include "mini_infer/core/tensor/device.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_output.h"
#include "mini_infer/nn/models/model.h"

namespace mtensor {

class Worker {
public:
    Worker(const std::filesystem::path& checkpoint_path, int max_batch_size, Device device);
    const CommonModelConfig& model_config() const noexcept { return model_config_; }

    // 启动时在本 Worker 的设备上跑一轮最大 prefill，返回额外内存峰值（字节），不分配 KV 块。
    std::size_t profile_run(std::size_t max_seq_len, std::size_t block_size);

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
