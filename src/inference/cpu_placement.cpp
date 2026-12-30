#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "inference/cpu_placement.h"
#include "core/runtime/cpu_info.h"
#include "core/runtime/parallel.h"

namespace mtensor {
namespace {

std::vector<int> OrderByL3(const std::vector<cpu::PhysicalCore>& cores) {
    std::map<std::string, std::vector<int>> domains;
    for (const auto& core : cores) domains[core.l3].push_back(core.cpu);
    std::vector<std::vector<int>> groups;
    for (auto& entry : domains) groups.push_back(std::move(entry.second));
    std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
        return a.size() != b.size() ? a.size() > b.size() : a.front() < b.front();
    });
    std::vector<int> cpus;
    for (const auto& group : groups) cpus.insert(cpus.end(), group.begin(), group.end());
    return cpus;
}

} // namespace

CpuTopology ReadCpuTopology(const cpu_set_t& allowed, const std::string& sysfs) {
    CpuTopology topology{allowed, {}, {}};
    std::vector<int> siblings;
    auto cores = cpu::ReadPhysicalCores(allowed, sysfs, siblings);
    if (cores.size() < 2) return topology;
    topology.cpus = OrderByL3(cores);
    topology.cpus.insert(topology.cpus.end(), siblings.begin(), siblings.end());

    const auto is_efficiency = [](const auto& core) { return core.efficiency; };
    if (!std::all_of(cores.begin(), cores.end(), is_efficiency)) {
        cores.erase(std::remove_if(cores.begin(), cores.end(), is_efficiency), cores.end());
    }

    // 先选可用核最多的插槽，再按该插槽内的 L3 排序。核数相同时选最小 CPU 号所在的插槽。
    std::map<int, int> counts;
    for (const auto& core : cores) ++counts[core.package];
    if (counts.size() > 1 && !counts.count(-1)) {
        const auto largest = std::max_element(cores.begin(), cores.end(), [&](const auto& a, const auto& b) {
            return counts.at(a.package) < counts.at(b.package);
        });
        const int package = largest->package;
        const auto other_package = [package](const auto& core) { return core.package != package; };
        cores.erase(std::remove_if(cores.begin(), cores.end(), other_package), cores.end());
    }
    topology.preferred = OrderByL3(cores);
    return topology;
}

ScopedCpuPlacement::ScopedCpuPlacement() {
    // 用户指定的放置（包括 OMP_PROC_BIND=false）优先于自动策略。
    const int budget = cpu::ParallelThreads();
    if (budget <= 1 || omp_get_dynamic() || std::getenv("OMP_PROC_BIND") || std::getenv("OMP_PLACES") ||
        std::getenv("GOMP_CPU_AFFINITY") || std::getenv("KMP_AFFINITY") || std::getenv("KMP_HW_SUBSET")) return;
    if (sched_getaffinity(0, sizeof(allowed_), &allowed_) != 0) return;

    // AsyncEngine 的构造和推理可能不在同一个线程；按执行线程的实际掩码缓存。
    static thread_local CpuTopology topology;
    if (!CPU_EQUAL(&topology.allowed, &allowed_)) topology = ReadCpuTopology(allowed_, "/sys");
    if (topology.preferred.empty()) return;
    const bool automatic = !std::getenv("OMP_NUM_THREADS") && omp_get_max_threads() == omp_get_num_procs();
    const auto& order = automatic ? topology.preferred : topology.cpus;
    const int threads = automatic ? std::min(budget, static_cast<int>(order.size())) : budget;
    if (threads > static_cast<int>(order.size())) return;

    bound_threads_.resize(threads);
    const auto* cpus = order.data();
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
