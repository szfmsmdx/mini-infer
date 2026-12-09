#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inference/worker.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/io/checkpoint.h"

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

ModelOutput Worker::execute(const ModelInput&) {
    throw std::logic_error("Worker::execute is not implemented");
}

} // namespace mtensor
