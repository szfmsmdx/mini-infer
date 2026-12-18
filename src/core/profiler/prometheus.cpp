#include <locale>
#include <sstream>

#include "core/profiler/metrics.h"
#include "mini_infer/core/runtime/memory_pool.h"

namespace mtensor::profile {

std::string Metrics::render_prometheus() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(15);
    const auto sample = [&](const char* name, const char* type, auto value) {
        out << "# TYPE mini_infer_" << name << ' ' << type << '\n'
            << "mini_infer_" << name << ' ' << value << '\n';
    };
    const auto stats = snapshot();
    sample("engine_up", "gauge", stats.engine_up);
    sample("engine_failures_total", "counter", stats.engine_failures);
    sample("requests_completed_total", "counter", stats.completed);
    sample("requests_cancelled_total", "counter", stats.cancelled);
    sample("requests_rejected_total", "counter", stats.rejected);
    sample("scheduling_failures_total", "counter", stats.scheduling_failures);
    sample("requests_waiting", "gauge", stats.waiting);
    sample("requests_running", "gauge", stats.running);
    sample("batch_size", "gauge", stats.batch_size);
    sample("schedule_steps_total", "counter", stats.steps);
    sample("schedule_seconds_total", "counter", stats.schedule_ns / 1e9);
    sample("preemptions_total", "counter", stats.preemptions);
    sample("prefill_tokens_total", "counter", stats.prefill);
    sample("decode_tokens_total", "counter", stats.decode);
    sample("generated_tokens_total", "counter", stats.generated);
    sample("prefix_hit_tokens_total", "counter", stats.prefix_hits);
    // 异常退出时 KV 可能只写了一部分，旧快照不能代表当前占用。
    if (stats.engine_up) sample("kv_blocks_used", "gauge", stats.kv_used);
    sample("kv_blocks_capacity", "gauge", stats.kv_capacity);
    const auto cpu = GetCPUMemoryStats();
    sample("cpu_pool_allocated_bytes", "gauge", cpu.allocated_bytes);
    sample("cpu_pool_cached_bytes", "gauge", cpu.cached_bytes);
#ifdef ENABLE_CUDA
    const auto cuda = GetCUDAMemoryStats();
    sample("cuda_pool_allocated_bytes", "gauge", cuda.allocated_bytes);
    sample("cuda_pool_cached_bytes", "gauge", cuda.cached_bytes);
#endif
    // 热路径每次只更新一个桶；抓取时转成 Prometheus 的累积桶。
    const auto histogram = [&](const char* name, const Histogram& h) {
        out << "# TYPE " << name << " histogram\n";
        std::uint64_t count = 0;
        for (std::size_t i = 0; i < h.limits.size(); ++i) {
            count += h.buckets[i];
            out << name << "_bucket{le=\"" << h.limits[i] << "\"} " << count << '\n';
        }
        count += h.buckets.back();
        out << name << "_bucket{le=\"+Inf\"} " << count << '\n'
            << name << "_sum " << h.sum_ns / 1e9 << '\n'
            << name << "_count " << count << '\n';
    };
    histogram("mini_infer_ttft_seconds", stats.ttft);
    histogram("mini_infer_itl_seconds", stats.itl);
    return out.str();
}

} // namespace mtensor::profile
