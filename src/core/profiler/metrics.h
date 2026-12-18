#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "mini_infer/inference/request_result.h"

namespace mtensor {
class BlockManager;

namespace profile {

#ifdef ENABLE_SERVER_STATS
// 每个 Server 持有一份。启动后只有推理线程写，HTTP 和日志只读已发布的快照。
class Metrics {
public:
    using Clock = std::chrono::steady_clock;

#ifdef ENABLE_METRICS
    struct Histogram {
        inline static constexpr std::array<double, 12> limits{
            .0005, .001, .002, .005, .01, .02, .05, .1, .25, .5, 1., 5.};
        std::array<std::uint64_t, limits.size() + 1> buckets{};
        std::uint64_t sum_ns = 0;
        void observe(Clock::duration latency);
    };
#endif

    struct Snapshot {
        bool engine_up = true;
        std::uint64_t waiting = 0, running = 0, kv_used = 0, kv_capacity = 0;
        std::uint64_t prefill = 0, prefix_hits = 0, generated = 0;
        std::uint64_t completed = 0, cancelled = 0, rejected = 0, decode = 0;
        std::uint64_t steps = 0, schedule_ns = 0, batch_size = 0, preemptions = 0;
        std::uint64_t scheduling_failures = 0, engine_failures = 0;
#ifdef ENABLE_METRICS
        Histogram ttft, itl;
#endif
    };

    explicit Metrics(bool detailed)
        : detailed_(detailed) {}
    Snapshot snapshot() const;
    // AsyncEngine 在调度器之外处理的终态：未入队就结束的请求，以及推理线程退出。
    void not_admitted(RequestStatus status);
    void stopped(bool failed, std::size_t pending_requests);
#ifdef ENABLE_METRICS
    std::string render_prometheus() const;
#endif

private:
    friend class SchedulerMetrics;
    void publish();

    const bool detailed_;
    Snapshot pending_; // 仅推理线程更新；调度结束和整批结果回填后各发布一次。
    mutable std::mutex mutex_;
    Snapshot published_;
};

// 只借用 Server 的计数器。周期日志与 Prometheus 都关闭时，不读时钟、不收集统计。
class SchedulerMetrics {
    using Clock = Metrics::Clock;

public:
    explicit SchedulerMetrics(Metrics* metrics)
        : metrics_(metrics) {}
    Clock::time_point now() const { return detailed() ? Clock::now() : Clock::time_point{}; }
    void prefill(std::size_t tokens, std::size_t hits) const {
        if (!metrics_) return;
        metrics_->pending_.prefill += tokens;
        metrics_->pending_.prefix_hits += hits;
    }
    void decode(std::size_t tokens) const {
        if (detailed()) metrics_->pending_.decode += tokens;
    }
    void scheduled(Clock::time_point start, std::size_t batch_size, const std::vector<RequestResult>& results) const;
    void publish(std::size_t waiting, std::size_t running, const BlockManager& blocks) const;
    void completed() const {
        if (detailed()) ++metrics_->pending_.completed;
    }
    void cancelled() const {
        if (detailed()) ++metrics_->pending_.cancelled;
    }
    void generated() const {
        if (metrics_) ++metrics_->pending_.generated;
    }
#ifdef ENABLE_METRICS
    void latency(Clock::duration elapsed, bool first) const {
        if (detailed()) (first ? metrics_->pending_.ttft : metrics_->pending_.itl).observe(elapsed);
    }
#endif

private:
    bool detailed() const { return metrics_ && metrics_->detailed_; }
    Metrics* metrics_;
};
#else
class Metrics;
class SchedulerMetrics {
    using Clock = std::chrono::steady_clock;

public:
    explicit SchedulerMetrics(Metrics*) {}
    Clock::time_point now() const { return {}; }
    void prefill(std::size_t, std::size_t) const {}
    void decode(std::size_t) const {}
    void scheduled(Clock::time_point, std::size_t, const std::vector<RequestResult>&) const {}
    void publish(std::size_t, std::size_t, const BlockManager&) const {}
    void generated() const {}
    void completed() const {}
    void cancelled() const {}
};
#endif

} // namespace profile
} // namespace mtensor
