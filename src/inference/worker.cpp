#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inference/worker.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/io/checkpoint.h"
#include "mini_infer/ops/sample.h"

namespace mtensor {
namespace {

std::unique_ptr<CausalLM> LoadCausalLM(const std::filesystem::path& checkpoint_path, Device device) {
    auto model = LoadCheckpoint(checkpoint_path, device).model;
    auto* lm = dynamic_cast<CausalLM*>(model.get());
    if (!lm) throw std::invalid_argument("Worker requires a CausalLM checkpoint");
    model.release();
    return std::unique_ptr<CausalLM>(lm);
}

} // namespace

Worker::Worker(const std::filesystem::path& checkpoint_path, int max_batch_size, Device device)
    : model_(LoadCausalLM(checkpoint_path, device)), model_config_(GetCommonModelConfig(model_->config())),
      device_(device), logits_buffer_({max_batch_size, model_config_.vocab_size}, Dtype::kFloat32, device_) {}

std::size_t Worker::profile_run(std::size_t max_seq_len, std::size_t block_size) {
    const auto batch_size = logits_buffer_.size(0);
    const auto context_len = static_cast<std::size_t>(model_config_.context_length);
    const auto prefill_len = std::min(max_seq_len, context_len);
    if (prefill_len > static_cast<std::size_t>(std::numeric_limits<int>::max() / batch_size)) {
        throw std::length_error("Profile prefill exceeds the ModelInput token range");
    }

    NoGradGuard no_grad;
    return MeasureDeviceMemoryPeak(device_, [&] {
        std::vector<ModelInputItem> batches;
        batches.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            Tensor ids({static_cast<int>(prefill_len)}, Dtype::kInt32, device_);
            ids.zero_();
            batches.emplace_back(std::move(ids), 0, std::vector<float*>{}, false);
        }
        ModelInput input(std::move(batches));
        input.profile_block_size_ = block_size;
        model_->forward(input);
    });
}

std::size_t ComputeKVCacheBudget(std::size_t available_bytes, std::size_t peak_bytes, double kv_cache_ratio) {
    if (available_bytes <= peak_bytes) return 0;
    const auto remaining = available_bytes - peak_bytes;
    return kv_cache_ratio == 1 ? remaining : static_cast<std::size_t>(remaining * kv_cache_ratio);
}

std::size_t Worker::compute_kv_cache_budget(std::size_t max_seq_len, std::size_t block_size, double kv_cache_ratio) {
    const auto peak = profile_run(max_seq_len, block_size);
    return ComputeKVCacheBudget(AvailableDeviceMemoryBytes(device_), peak, kv_cache_ratio);
}

ModelOutput Worker::execute(const ModelInput& input) {
    const auto& batches = input.batches();
    if (batches.empty() || batches.size() > static_cast<std::size_t>(logits_buffer_.size(0))) {
        throw std::invalid_argument("Worker batch size must be in [1, max_batch_size]");
    }

    NoGradGuard no_grad;
    ModelOutput output;
    std::vector<std::int32_t> sample_rows;
    output.batches.reserve(batches.size());
    sample_rows.reserve(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto row = static_cast<int>(i);
        output.batches.push_back({batches[i].req_id().value(), logits_buffer_[row], std::nullopt});
        if (batches[i].need_sample()) sample_rows.push_back(row);
    }

    const Tensor logits = model_->forward(input);
    const auto& offsets = input.cu_seqlens_q();
    for (std::size_t i = 0; i < batches.size(); ++i) {
        output.batches[i].logits.copy_(logits[offsets[i + 1] - 1]);
    }
    if (!sample_rows.empty()) {
        const Tensor token_ids = greedy_sample(logits_buffer_, sample_rows).to(Device::kCPU);
        const auto* ids = static_cast<const std::int32_t*>(token_ids.data_ptr());
        for (std::size_t i = 0; i < sample_rows.size(); ++i) {
            output.batches[sample_rows[i]].sample_token = ids[i];
        }
    }
    return output;
}

} // namespace mtensor
