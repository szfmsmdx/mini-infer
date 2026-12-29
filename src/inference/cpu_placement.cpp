#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "inference/cpu_placement.h"
#include "backend/cpu/parallel.h"

namespace mtensor {
namespace {

struct CpuTopology {
    cpu_set_t allowed{};
    std::vector<int> cpus;
    int cores = 0;
};

std::string SharedL3(const std::string& path) {
    for (int index = 0;; ++index) {
        const auto cache = path + "/cache/index" + std::to_string(index);
        int level;
        if (!(std::ifstream(cache + "/level") >> level)) return {};
        if (level == 3) {
            std::string cpus;
            std::ifstream(cache + "/shared_cpu_list") >> cpus;
            return cpus;
        }
    }
}

CpuTopology ReadTopology(const cpu_set_t& allowed) {
    CpuTopology topology{allowed, {}, 0};
    std::map<std::string, std::vector<int>> domains;
    std::set<std::string> cores;
    std::vector<int> siblings;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        const auto path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        std::string core;
        if (!(std::ifstream(path + "/topology/thread_siblings_list") >> core)) return topology;
        // 先过滤可用 CPU。同一物理核可能只有第二个硬件线程对容器可见。
        if (!cores.insert(core).second) {
            siblings.push_back(cpu);
            continue;
        }
        const auto cache = SharedL3(path);
        if (cache.empty()) return topology;
        domains[cache].push_back(cpu);
    }

    // 先用可用物理核最多的 L3，最后才补 SMT 兄弟。
    std::vector<std::vector<int>> groups;
    for (auto& entry : domains) groups.push_back(std::move(entry.second));
    std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
        return a.size() != b.size() ? a.size() > b.size() : a.front() < b.front();
    });
    for (const auto& group : groups) topology.cpus.insert(topology.cpus.end(), group.begin(), group.end());
    topology.cores = static_cast<int>(cores.size());
    topology.cpus.insert(topology.cpus.end(), siblings.begin(), siblings.end());
    return topology;
}

} // namespace

ScopedCpuPlacement::ScopedCpuPlacement() {
    // 用户指定的放置（包括 OMP_PROC_BIND=false）优先于自动策略。
    const int budget = cpu::ParallelThreads();
    if (budget <= 1 || omp_get_dynamic() || std::getenv("OMP_PROC_BIND") || std::getenv("OMP_PLACES") ||
        std::getenv("GOMP_CPU_AFFINITY") || std::getenv("KMP_AFFINITY") || std::getenv("KMP_HW_SUBSET")) return;
    if (sched_getaffinity(0, sizeof(allowed_), &allowed_) != 0) return;

    // AsyncEngine 的构造和推理可能不在同一个线程；按执行线程的实际掩码缓存。
    static thread_local CpuTopology topology;
    if (!CPU_EQUAL(&topology.allowed, &allowed_)) topology = ReadTopology(allowed_);
    if (topology.cores < 2) return;
    int threads = budget;
    if (!std::getenv("OMP_NUM_THREADS") && omp_get_max_threads() == omp_get_num_procs()) {
        // 默认每四个可用物理核留一个给其他工作。显式 OpenMP 预算不打折。
        threads = std::min(budget, topology.cores - topology.cores / 4);
    }
    if (threads > static_cast<int>(topology.cpus.size())) return;

    bound_threads_.resize(threads);
    const auto* cpus = topology.cpus.data();
#pragma omp parallel num_threads(threads)
    {
        const int rank = omp_get_thread_num();
        cpu_set_t original;
        if (omp_get_num_threads() == threads && sched_getaffinity(0, sizeof(original), &original) == 0 &&
            CPU_EQUAL(&original, &allowed_)) {
            cpu_set_t target;
            CPU_ZERO(&target);
            CPU_SET(cpus[rank], &target);
            if (sched_setaffinity(0, sizeof(target), &target) == 0) {
                bound_threads_[rank] = static_cast<pid_t>(syscall(SYS_gettid));
            }
        }
    }
    // 线程组缩小、已有单独绑核或绑定失败时，撤销本轮已做的修改。
    if (std::find(bound_threads_.begin(), bound_threads_.end(), 0) != bound_threads_.end()) {
        restore_affinity();
        return;
    }
    if (threads != budget) {
        previous_threads_ = omp_get_max_threads();
        omp_set_num_threads(threads);
    }
}

ScopedCpuPlacement::~ScopedCpuPlacement() {
    if (previous_threads_) omp_set_num_threads(previous_threads_);
    restore_affinity();
}

void ScopedCpuPlacement::restore_affinity() noexcept {
    // OpenMP 不保证下一并行区复用同一批系统线程，按实际修改过的 TID 恢复。
    for (const auto tid : bound_threads_) {
        if (tid > 0) sched_setaffinity(tid, sizeof(allowed_), &allowed_);
    }
    bound_threads_.clear();
}

} // namespace mtensor
#endif
