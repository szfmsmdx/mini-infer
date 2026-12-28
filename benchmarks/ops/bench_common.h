#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "workload.h"

namespace benchmark {

// 记录调用线程可用的并行预算，不等同于每个 kernel 的实际并发度。
// 未传 --threads 时保留调用方的 OpenMP 设置。
inline int ConfigureCpuThreads(int requested) {
#if defined(_OPENMP) && __has_include(<omp.h>)
    if (requested) {
        omp_set_dynamic(0);
        omp_set_num_threads(requested);
    }
    int threads = omp_get_max_threads();
#if _OPENMP >= 200805
    threads = std::min(threads, omp_get_thread_limit());
#endif
    if (requested && threads != requested) throw std::runtime_error("--threads exceeds the OpenMP thread limit");
    return threads;
#else
    if (requested > 1) throw std::runtime_error("--threads > 1 requires an OpenMP build");
    return 1;
#endif
}

template <typename Run>
double TimeMs(Run run) {
    const auto start = std::chrono::steady_clock::now();
    run();
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

template <typename Samples>
double Mean(const Samples& samples) {
    return std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
}

template <typename Samples>
double Median(Samples samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
}

template <typename RunMini, typename RunGgml>
void Warmup(RunMini run_mini, RunGgml run_ggml, int count) {
    for (int i = 0; i < count; ++i) {
        run_mini();
        run_ggml();
    }
}

// 两组 samples 由调用方按相同采样次数创建，回调定义各自的计时边界。
template <typename RunMini, typename RunGgml, typename Samples>
void MeasureAlternating(RunMini run_mini, RunGgml run_ggml,
                        Samples& mini, Samples& ggml) {
    for (std::size_t i = 0; i < mini.size(); ++i) {
        if (i % 2 == 0) {
            mini[i] = TimeMs(run_mini);
            ggml[i] = TimeMs(run_ggml);
        } else {
            ggml[i] = TimeMs(run_ggml);
            mini[i] = TimeMs(run_mini);
        }
    }
}

inline std::string WorkloadHeader(char sep) {
    return std::string("flops") + sep + "bytes" + sep + "flop_per_byte" + sep +
           "mini_tflops" + sep + "ggml_tflops" + sep + "mini_gb_per_s" + sep + "ggml_gb_per_s";
}

// 与已有的 Matmul GFLOP/s 一样按均值计算。没有计时结果时保留工作量，吞吐列留空。
inline std::string WorkloadFields(const Workload& work, char sep, double mini_ms = 0, double ggml_ms = 0) {
    std::ostringstream out;
    out << std::setprecision(9) << work.flops << sep << work.bytes << sep << work.FlopsPerByte() << sep;
    if (mini_ms > 0) out << work.Tflops(mini_ms);
    out << sep;
    if (ggml_ms > 0) out << work.Tflops(ggml_ms);
    out << sep;
    if (mini_ms > 0) out << work.GbPerSecond(mini_ms);
    out << sep;
    if (ggml_ms > 0) out << work.GbPerSecond(ggml_ms);
    return out.str();
}

}  // namespace benchmark
