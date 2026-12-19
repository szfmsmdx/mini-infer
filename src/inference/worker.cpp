#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inference/worker.h"
#include "core/profiler/profiler.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/ops/sample.h"
#include "utils/logger.h"

namespace mtensor {

Worker::Worker(const InferenceConfig& inference_config, const ModelConfig& model_config)
    : inference_config_(inference_config) {
    const auto common = GetCommonModelConfig(model_config);
    sampling_config_ = SamplingConfig::load_from_model(common);
    model_ = LoadCausalLM(model_config, inference_config.device);
    logits_buffer_ = Tensor({static_cast<int>(inference_config.scheduler_config.max_batch_size), common.vocab_size},
                            Dtype::kFloat32, inference_config.device);
    profile::RegisterLayers(common.layers);
}

std::size_t Worker::profile_run() {
    profile::Scope probe(profile::Tag::KVProbe);
    // 先按满批估算：每条序列取有效上下文长度，试跑的总 token 数不能超过 ModelInput 的 int 范围。
    const auto context_length = GetCommonModelConfig(model_->config()).context_length;
    const auto prefill_len = std::min<std::size_t>(inference_config_.max_seq_len, context_length);
    const auto max_batch_size = logits_buffer_.size(0);
    const auto max_batched_tokens = inference_config_.scheduler_config.max_batched_tokens;
    const auto full_batch_tokens = static_cast<std::uint64_t>(prefill_len) * max_batch_size;
    const auto profile_tokens = std::min<std::uint64_t>(full_batch_tokens, max_batched_tokens);
    if (profile_tokens == 0 || profile_tokens > std::numeric_limits<int>::max()) {
        throw std::length_error("Profile prefill exceeds the ModelInput token range");
    }

    // 满批放得下就保持原样；超预算才缩小批次。例如每条最长 32，预算 70，就放 32 + 32 + 6。
    int batch_size = max_batch_size;
    std::size_t tail_tokens = 0;
    if (full_batch_tokens > max_batched_tokens) {
        tail_tokens = max_batched_tokens % prefill_len;
        batch_size = static_cast<int>(max_batched_tokens / prefill_len) + (tail_tokens != 0);
    }

    // 在峰值统计范围内构造输入并跑一次前向，把输入张量的分配也计入设备内存峰值。
    NoGradGuard no_grad;
    return MeasureDeviceMemoryPeak(inference_config_.device, [&] {
        std::vector<ModelInputItem> batches;
        batches.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            const auto len = (i == batch_size - 1 && tail_tokens != 0) ? tail_tokens : prefill_len;
            Tensor ids({static_cast<int>(len)}, Dtype::kInt32, inference_config_.device);
            ids.zero_();
            batches.emplace_back(std::move(ids), 0, std::vector<float*>{}, false);
        }

        // 试跑时还没有 KV 块池，只传块大小，供注意力后端估算页表空间。
        ModelInput input(std::move(batches));
        input.profile_block_size_ = inference_config_.cache_config.block_size;
        model_->forward(input);
    });
}

std::size_t ComputeKVCacheBudget(std::size_t available_bytes, std::size_t peak_bytes, double kv_cache_ratio) {
    if (available_bytes <= peak_bytes) return 0;
    const auto remaining = available_bytes - peak_bytes;
    return kv_cache_ratio == 1 ? remaining : static_cast<std::size_t>(remaining * kv_cache_ratio);
}

std::size_t Worker::compute_kv_cache_budget() {
    const auto peak = profile_run();
    const auto available = AvailableDeviceMemoryBytes(inference_config_.device);
    const auto ratio = inference_config_.cache_config.kv_cache_ratio;
    const auto budget = ComputeKVCacheBudget(available, peak, ratio);
    if (logger.has_server_output()) {
        constexpr double mib = 1024.0 * 1024.0;
        std::ostringstream message;
        message << "Memory | available=" << available / mib << " MiB  prefill_peak=" << peak / mib
                << " MiB  kv_cache_ratio=" << ratio << "  kv_budget=" << budget / mib << " MiB";
        logger.progress(message.str());
    }
    return budget;
}

ModelOutput Worker::execute(const ModelInput& input) {
    profile::Scope execute(profile::Tag::Execute);
    const auto& batches = input.batches();
    if (batches.empty() || batches.size() > static_cast<std::size_t>(logits_buffer_.size(0))) {
        throw std::invalid_argument("Worker batch size must be in [1, max_batch_size]");
    }

    NoGradGuard no_grad;

    profile::Context phase(input);
    // 每条请求的输出借用 logits_buffer_ 的一行；sample_rows 只记录本轮需要采样的行号。
    ModelOutput output;
    std::vector<std::int32_t> sample_rows;
    output.batches.reserve(batches.size());
    sample_rows.reserve(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto row = static_cast<int>(i);
        output.batches.push_back({batches[i].req_id().value(), logits_buffer_[row], std::nullopt});
        if (batches[i].need_sample()) sample_rows.push_back(row);
    }

    // 前向输出按输入 token 排行。第 i 条请求的末行是 offsets[i + 1] - 1，用它预测下一个 token。
    const Tensor logits = model_->forward(input);
    const auto& offsets = input.cu_seqlens_q();
    for (std::size_t i = 0; i < batches.size(); ++i) {
        output.batches[i].logits.copy_(logits[offsets[i + 1] - 1].to(logits_buffer_.dtype()));
    }

    // 在模型设备上对选中的行做贪心采样，只将选出的 ID 读到 CPU。
    // ids[i] 对应原批次的 sample_rows[i] 行；Scheduler 根据该请求的采样结果判断是否结束。
    if (!sample_rows.empty()) {
        profile::Scope sample(profile::Tag::Sample);
        const Tensor token_ids = greedy_sample(logits_buffer_, sample_rows).to(Device::kCPU);
        const auto* ids = static_cast<const std::int32_t*>(token_ids.data_ptr());
        for (std::size_t i = 0; i < sample_rows.size(); ++i) {
            auto& item = output.batches[sample_rows[i]];
            item.sample_token = ids[i];
            item.is_eos = !inference_config_.ignore_eos && sampling_config_.is_eos(ids[i]);
        }
    }
    return output;
}

} // namespace mtensor
