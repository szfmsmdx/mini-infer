#include <iomanip>
#include <locale>
#include <sstream>

#include "server/stats_log.h"
#include "utils/logger.h"

namespace mtensor {

void RequestStats::record(const RequestResult& result) {
    if (result.cached_prompt_tokens) cached = result.cached_prompt_tokens;
    if (result.token_id) ++generated;
}

std::string RequestStats::summary() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "prompt=" << prompt;
    if (cached) {
        out << " cached=" << *cached << " hit=" << std::fixed << std::setprecision(1)
            << 100.0 * *cached / prompt << '%';
    }
    out << " tokens=" << generated;
    return out.str();
}

void EngineLog::poll(const profile::Metrics& metrics, bool flush) {
    const auto now = Clock::now();
    if (!flush && now - last_ < interval_) return;

    const double seconds = std::chrono::duration<double>(now - last_).count();
    if (seconds <= 0) return;
    const auto current = metrics.snapshot();
    // 前向失败时只保留历史累计值，不能继续用退出前的队列和 KV 占用计算周期日志。
    if (!current.engine_up && (!flush || current.engine_failures)) return;
    const auto prefill = current.prefill - previous_.prefill;
    const auto generated = current.generated - previous_.generated;
    const auto hits = current.prefix_hits - previous_.prefix_hits;
    const bool busy = current.running || current.waiting || previous_.running || previous_.waiting;
    last_ = now;
    previous_ = current;
    // 空闲窗口也推进时间基线，避免把之前整段空闲时间算入下一次吞吐。
    if (!busy && !prefill && !generated && !hits) return;

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(1)
        << "Engine | Prefill: " << prefill / seconds << " tok/s"
        << " | Generation: " << generated / seconds << " tok/s"
        << " | Running: " << current.running << " | Waiting: " << current.waiting
        << " | KV usage: " << 100.0 * current.kv_used / current.kv_capacity << '%'
        << " | Prefix hit: ";
    if (hits + prefill)
        out << 100.0 * hits / (hits + prefill) << '%';
    else
        out << "n/a";
    logger.info(out.str());
}

} // namespace mtensor
