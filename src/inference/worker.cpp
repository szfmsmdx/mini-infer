#include <algorithm>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inference/worker.h"
#include "core/profiler/profiler.h"
#include "core/runtime/cpu_affinity.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/ops/sample.h"
#include "utils/logger.h"
#include "utils/timing.h"

namespace mtensor {

Worker::Worker(const InferenceConfig& inference_config, const ModelConfig& model_config)
    : inference_config_(inference_config), buffer_manager_(inference_config.device) {
    sampling_config_ = SamplingConfig::load_from_model(model_config);
    model_load_ms_ = TimeMs([&] {
        model_ = LoadCausalLM(model_config, inference_config.device, inference_config.load_config);
    });
    max_input_tokens_ = inference_config.resolve_max_input_tokens(model_config.context_length);
    if (inference_config.device == Device::kCUDA) {
        input_ids_buffer_ = buffer_manager_.create_buffer("input_ids", {max_input_tokens_}, Dtype::kInt32);
    }
    model_->prepare_buffers(buffer_manager_, max_input_tokens_);
    const int max_batch_size = static_cast<int>(inference_config.scheduler_config.max_batch_size);
    logits_buffer_ = buffer_manager_.create_buffer("logits", {max_batch_size, model_config.vocab_size}, Dtype::kFloat32);
    profile::RegisterLayers(model_config.layers);
}

std::size_t Worker::profile_run() {
    profile::Scope probe(profile::Tag::KVProbe);
    // 试跑与常驻激活使用同一份单轮预算，每条序列的历史补到有效上下文长度。
    const auto context_length = model_->config().context_length;
    const auto kv_dtype = inference_config_.cache_config.resolve_kv_cache_dtype(model_->config().dtype);
    const auto prefill_len = std::min<std::size_t>(inference_config_.max_seq_len, context_length);
    const int tokens = max_input_tokens_;
    const int batch_size = std::min(logits_buffer_.size(0), tokens);

    // 与实际调度一样在 CPU 合批，试跑复用已经登记的 CUDA 上传区。
    NoGradGuard no_grad;
    return MeasureDeviceMemoryPeak(inference_config_.device, [&] {
        std::vector<ModelInputItem> batches;
        batches.reserve(batch_size);
        for (int i = 0; i < batch_size; ++i) {
            const int len = tokens / batch_size + (i < tokens % batch_size);
            // 未输入的前缀只计长度，让注意力仍按最大上下文估算页表和临时空间。
            batches.emplace_back(len, prefill_len - len, KVBlockTable{kv_dtype, {}, inference_config_.device}, false);
        }

        // 试跑时还没有 KV 块池，按配置的块大小估算页表空间。
        ModelInput input(std::move(batches), full({tokens}, 0, Dtype::kInt32));
        input.profile_block_size_ = inference_config_.cache_config.block_size;
        compute_logits(input);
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
        message << "Memory | available=" << available / mib << " MiB  buffers="
                << buffer_manager_.get_buffer_memory_used() / mib << " MiB  prefill_peak=" << peak / mib
                << " MiB  kv_cache_ratio=" << ratio << "  kv_budget=" << budget / mib << " MiB";
        logger.progress(message.str());
    }
    return budget;
}

void Worker::compute_logits(const ModelInput& input) {
    const auto rows = static_cast<int>(input.batches().size());
    Tensor active = logits_buffer_.narrow(0, 0, rows);
    const int count = input.cu_seqlens_q().back();
    if (count > max_input_tokens_) throw std::length_error("Worker input exceeds buffer capacity");

    if (inference_config_.device == Device::kCPU) {
        [[maybe_unused]] ScopedCpuAffinity affinity;
        model_->forward(input, /*last_only=*/true, &active);
    } else if (input.input_ids().device() == Device::kCPU) {
        const auto prepared = input.upload_ids(input_ids_buffer_, model_->config().context_length);
        model_->forward(prepared, /*last_only=*/true, &active);
    } else {
        model_->forward(input, /*last_only=*/true, &active);
    }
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

    compute_logits(input);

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
