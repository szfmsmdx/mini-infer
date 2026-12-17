#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "inference/request.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/inference/request_result.h"

namespace mtensor {
class BlockManager;

namespace profile {

#ifdef ENABLE_SERVER_STATS
// 每个 Server 一份。日志和 /metrics 只读计数，不访问调度队列和块表。
class Metrics {
public:
    using Clock = std::chrono::steady_clock;
    struct Snapshot {
        std::uint64_t waiting, running, kv_used, kv_capacity;
        std::uint64_t prefill, prefix_hits, generated;
    };

    explicit Metrics(bool detailed)
        : detailed_(detailed) {}
    Snapshot snapshot() const;
#ifdef ENABLE_METRICS
    std::string render_prometheus() const;
#endif

private:
    friend class SchedulerMetrics;

    void queues(std::size_t waiting, std::size_t running, const BlockManager& blocks);
    void scheduled(Clock::time_point start, const std::vector<ModelInputItem>& batch,
                   const std::vector<RequestResult>& results);
    void token(Clock::time_point& previous, Clock::time_point now, bool first);

    const bool detailed_;
    std::atomic_uint64_t waiting_{0}, running_{0}, kv_used_{0}, kv_capacity_{0};
    std::atomic_uint64_t prefill_{0}, prefix_hits_{0}, generated_{0};

    struct Histogram {
        inline static constexpr std::array<double, 12> limits{
            .0005, .001, .002, .005, .01, .02, .05, .1, .25, .5, 1., 5.};
        std::array<std::atomic_uint64_t, limits.size() + 1> buckets{};
        std::atomic_uint64_t sum_ns{0};
        void observe(Clock::duration latency);
    };
    Histogram ttft_, itl_;
    std::atomic_uint64_t completed_{0}, cancelled_{0}, decode_{0};
    std::atomic_uint64_t steps_{0}, schedule_ns_{0}, batch_size_{0}, preemptions_{0}, failed_{0};
};

// Server 与 Scheduler 在同一线程构造。只在构造期间传递借用指针，避免改动 Engine 接口。
struct MetricsBinding {
    explicit MetricsBinding(Metrics* metrics)
        : previous(std::exchange(current, metrics)) {}
    ~MetricsBinding() { current = previous; }
    MetricsBinding(const MetricsBinding&) = delete;
    MetricsBinding& operator=(const MetricsBinding&) = delete;

    inline static thread_local Metrics* current = nullptr;
    Metrics* previous;
};

// 只在构造时借用 Server 的计数器。未启用监控时不读时钟、不遍历批次。
class SchedulerMetrics {
    using Clock = Metrics::Clock;

public:
    Clock::time_point now() const { return detailed() ? Clock::now() : Clock::time_point{}; }
    void scheduled(Clock::time_point start, const std::vector<ModelInputItem>& batch,
                   const std::vector<RequestResult>& results) const {
        if (metrics_) metrics_->scheduled(start, batch, results);
    }
    void queues(std::size_t waiting, std::size_t running, const BlockManager& blocks) const {
        if (metrics_) metrics_->queues(waiting, running, blocks);
    }
    void completed() const {
        if (detailed()) metrics_->completed_.fetch_add(1, std::memory_order_relaxed);
    }
    void cancelled() const {
        if (detailed()) metrics_->cancelled_.fetch_add(1, std::memory_order_relaxed);
    }
#ifdef ENABLE_METRICS
    void enqueued(Request& request) const {
        if (detailed()) request.last_token_time_ = Clock::now();
    }
#else
    void enqueued(Request&) const {}
#endif
    void token([[maybe_unused]] Request& request, [[maybe_unused]] Clock::time_point now) const {
        if (!metrics_) return;
        metrics_->generated_.fetch_add(1, std::memory_order_relaxed);
#ifdef ENABLE_METRICS
        if (metrics_->detailed_) metrics_->token(request.last_token_time_, now, request.num_generated_tokens() == 1);
#endif
    }

private:
    bool detailed() const { return metrics_ && metrics_->detailed_; }
    Metrics* metrics_ = MetricsBinding::current;
};
#else
class SchedulerMetrics {
    using Clock = std::chrono::steady_clock;

public:
    Clock::time_point now() const { return {}; }
    void enqueued(Request&) const {}
    void scheduled(Clock::time_point, const std::vector<ModelInputItem>&, const std::vector<RequestResult>&) const {}
    void queues(std::size_t, std::size_t, const BlockManager&) const {}
    void token(Request&, Clock::time_point) const {}
    void completed() const {}
    void cancelled() const {}
};
#endif

} // namespace profile
} // namespace mtensor
