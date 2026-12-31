#pragma once

#include <optional>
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
    explicit ScopedCpuAffinity(std::optional<int> requested_threads = std::nullopt);
    ~ScopedCpuAffinity();
    ScopedCpuAffinity(const ScopedCpuAffinity&) = delete;
    ScopedCpuAffinity& operator=(const ScopedCpuAffinity&) = delete;

private:
#if defined(_OPENMP) && __has_include(<omp.h>)
    int previous_threads_ = 0;
#endif
#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
    int bind_threads(int thread_budget, bool auto_select_cores);
    void restore_affinity() noexcept;

    struct Binding {
        pid_t tid = 0;
        int cpu = 0;
    };
    cpu_set_t allowed_mask_;
    std::vector<Binding> thread_bindings_;
#endif
};

} // namespace mtensor
