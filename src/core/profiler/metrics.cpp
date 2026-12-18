#include <algorithm>

#include "core/profiler/metrics.h"
#include "inference/block_manager.h"

namespace mtensor::profile {
namespace {
std::uint64_t Nanoseconds(Metrics::Clock::duration duration) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}
} // namespace

Metrics::Snapshot Metrics::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return published_;
}

void Metrics::publish() {
    // 锁只保护整份快照的复制。逐 token 更新、日志格式化和 HTTP 输出都不持锁。
    std::lock_guard<std::mutex> lock(mutex_);
    published_ = pending_;
}

void Metrics::not_admitted(RequestStatus status) {
    if (!detailed_) return;
    if (status == RequestStatus::kCancelled) ++pending_.cancelled;
    if (status == RequestStatus::kError) ++pending_.rejected;
    publish();
}

void Metrics::stopped(bool failed, std::size_t pending_requests) {
    // 异常可能发生在更新一批结果的中途。保留最后一次完整发布的累计值，不提交半批数据。
    std::lock_guard<std::mutex> lock(mutex_);
    published_.engine_up = false;
    published_.waiting = 0;
    published_.running = 0;
    published_.batch_size = 0;
    if (failed) {
        ++published_.engine_failures;
    } else {
        // 已入队的取消由 Scheduler 统计，这里只补尚未分配 ID 的请求。
        published_.cancelled += pending_requests;
    }
}

void SchedulerMetrics::publish(std::size_t waiting, std::size_t running, const BlockManager& blocks) const {
    if (!metrics_) return;
    auto& stats = metrics_->pending_;
    stats.waiting = waiting;
    stats.running = running;
    stats.kv_used = blocks.num_blocks() - blocks.num_free_blocks();
    stats.kv_capacity = blocks.num_blocks();
    metrics_->publish();
}

void SchedulerMetrics::scheduled(Clock::time_point start, std::size_t batch_size,
                                 const std::vector<RequestResult>& results) const {
    if (!detailed()) return;
    auto& stats = metrics_->pending_;
    stats.schedule_ns += Nanoseconds(Clock::now() - start);
    ++stats.steps;
    stats.batch_size = batch_size;
    for (const auto& result : results) {
        if (result.status == RequestStatus::kWaiting) ++stats.preemptions;
        if (result.status == RequestStatus::kError) ++stats.scheduling_failures;
    }
}

#ifdef ENABLE_METRICS
void Metrics::Histogram::observe(Clock::duration latency) {
    const auto seconds = std::chrono::duration<double>(latency).count();
    const auto index = std::lower_bound(limits.begin(), limits.end(), seconds) - limits.begin();
    ++buckets[index];
    sum_ns += Nanoseconds(latency);
}
#endif

} // namespace mtensor::profile
