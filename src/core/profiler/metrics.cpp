#include <algorithm>

#include "core/profiler/metrics.h"
#include "inference/block_manager.h"

namespace mtensor::profile {
namespace {
constexpr auto relaxed = std::memory_order_relaxed;

std::uint64_t Nanoseconds(Metrics::Clock::duration duration) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}
} // namespace

Metrics::Snapshot Metrics::snapshot() const {
    return {waiting_.load(relaxed), running_.load(relaxed), kv_used_.load(relaxed), kv_capacity_.load(relaxed),
            prefill_.load(relaxed), prefix_hits_.load(relaxed), generated_.load(relaxed)};
}

void Metrics::queues(std::size_t waiting, std::size_t running, const BlockManager& blocks) {
    waiting_.store(waiting, relaxed);
    running_.store(running, relaxed);
    kv_used_.store(blocks.num_blocks() - blocks.num_free_blocks(), relaxed);
    kv_capacity_.store(blocks.num_blocks(), relaxed);
}

void Metrics::scheduled(Clock::time_point start, const std::vector<ModelInputItem>& batch,
                        const std::vector<RequestResult>& results) {
    if (detailed_) {
        schedule_ns_.fetch_add(Nanoseconds(Clock::now() - start), relaxed);
        steps_.fetch_add(1, relaxed);
        batch_size_.store(batch.size(), relaxed);
        for (const auto& result : results) {
            if (result.status == RequestStatus::kWaiting) preemptions_.fetch_add(1, relaxed);
            if (result.status == RequestStatus::kError) failed_.fetch_add(1, relaxed);
        }
    }
    // 只统计本轮真正入批的 token。恢复被抢占的请求时，命中与重算也按本轮计。
    std::size_t prefill = 0, decode = 0, hits = 0;
    for (const auto& item : batch) {
        if (item.is_decode()) {
            decode += item.num_input_tokens();
        } else {
            prefill += item.num_input_tokens();
            hits += item.kv_len();
        }
    }
    if (prefill) prefill_.fetch_add(prefill, relaxed);
    if (hits) prefix_hits_.fetch_add(hits, relaxed);
    if (detailed_ && decode) decode_.fetch_add(decode, relaxed);
}

void Metrics::Histogram::observe(Clock::duration latency) {
    const auto seconds = std::chrono::duration<double>(latency).count();
    const auto index = std::lower_bound(limits.begin(), limits.end(), seconds) - limits.begin();
    buckets[index].fetch_add(1, relaxed);
    sum_ns.fetch_add(Nanoseconds(latency), relaxed);
}

void Metrics::token(Clock::time_point& previous, Clock::time_point now, bool first) {
    (first ? ttft_ : itl_).observe(now - previous);
    previous = now;
}

} // namespace mtensor::profile
