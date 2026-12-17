#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>

#include "core/profiler/metrics.h"
#include "mini_infer/inference/request_result.h"

namespace mtensor {

// 跟随单条 SSE 流，只保留计数，不保存请求内容。
struct RequestStats {
    std::size_t prompt;
    std::optional<std::size_t> cached = std::nullopt;
    std::size_t generated = 0;

    void record(const RequestResult& result);
    std::string summary() const;
};

// 只在服务主线程读快照。刷新日志不清零 Prometheus 使用的累计计数。
class EngineLog {
public:
    explicit EngineLog(std::chrono::seconds interval)
        : interval_(interval) {}
    void poll(const profile::Metrics& metrics, bool flush);

private:
    using Clock = std::chrono::steady_clock;
    std::chrono::seconds interval_;
    Clock::time_point last_ = Clock::now();
    profile::Metrics::Snapshot previous_{};
};

} // namespace mtensor
