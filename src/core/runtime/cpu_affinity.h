#pragma once

#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
#include <sched.h>
#include <string>
#include <sys/types.h>
#include <vector>
#endif

namespace mtensor {

#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
struct CpuTopology {
    cpu_set_t allowed{};
    std::vector<int> cpus;      // 显式线程数可用全部逻辑 CPU，物理核排在 SMT 兄弟之前。
    std::vector<int> preferred; // 默认每个候选物理核只用一个线程。
};

CpuTopology ReadCpuTopology(const cpu_set_t& allowed, const std::string& sysfs);
#endif

// 临时调整 OpenMP 线程的 CPU 亲和性和线程数，退出作用域时恢复。
class ScopedCpuAffinity {
public:
#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
    ScopedCpuAffinity();
    ~ScopedCpuAffinity();
    ScopedCpuAffinity(const ScopedCpuAffinity&) = delete;
    ScopedCpuAffinity& operator=(const ScopedCpuAffinity&) = delete;

private:
    void restore_affinity() noexcept;

    cpu_set_t allowed_;
    std::vector<pid_t> bound_threads_;
    int previous_threads_ = 0;
#else
    ScopedCpuAffinity() = default;
#endif
};

} // namespace mtensor
