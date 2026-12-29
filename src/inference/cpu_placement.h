#pragma once

#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
#include <sched.h>
#include <sys/types.h>
#include <vector>
#endif

namespace mtensor {

// 只在一次 CPU 前向期间借用调用方的 OpenMP 线程组。
class ScopedCpuPlacement {
public:
#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
    ScopedCpuPlacement();
    ~ScopedCpuPlacement();
    ScopedCpuPlacement(const ScopedCpuPlacement&) = delete;
    ScopedCpuPlacement& operator=(const ScopedCpuPlacement&) = delete;

private:
    void restore_affinity() noexcept;

    cpu_set_t allowed_;
    std::vector<pid_t> bound_threads_;
    int previous_threads_ = 0;
#else
    ScopedCpuPlacement() = default;
#endif
};

} // namespace mtensor
