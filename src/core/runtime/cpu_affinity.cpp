#include <optional>
#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>
#include <vector>
#endif

#include "core/runtime/cpu_affinity.h"
#include "core/runtime/cpu_info.h"
#include "core/runtime/parallel.h"

namespace mtensor {

ScopedCpuAffinity::ScopedCpuAffinity([[maybe_unused]] std::optional<int> requested_threads) {
#if defined(_OPENMP) && __has_include(<omp.h>)
    const int previous_threads = omp_get_max_threads();
    int num_threads = requested_threads.value_or(previous_threads);
#ifdef __linux__
    const bool auto_select_cores = !requested_threads && !std::getenv("OMP_NUM_THREADS") &&
                                   previous_threads == omp_get_num_procs();
    // 先选核，再修改线程数。拓扑探测或分配失败时不改变调用方的 OpenMP 设置。
    if (!omp_in_parallel()) {
        const int thread_budget = requested_threads ? num_threads : cpu::ParallelThreads();
        const int bound_threads = bind_threads(thread_budget, auto_select_cores);
        if (bound_threads > 0) num_threads = bound_threads;
    }
#endif
    if (num_threads != previous_threads) {
        previous_threads_ = previous_threads;
        omp_set_num_threads(num_threads);
    }
#endif
}

ScopedCpuAffinity::~ScopedCpuAffinity() {
#if defined(_OPENMP) && __has_include(<omp.h>)
    if (previous_threads_) omp_set_num_threads(previous_threads_);
#ifdef __linux__
    restore_affinity();
#endif
#endif
}

#if defined(__linux__) && defined(_OPENMP) && __has_include(<omp.h>)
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

int ScopedCpuAffinity::bind_threads(int thread_budget, bool auto_select_cores) {
    // 用户指定的亲和性设置（包括 OMP_PROC_BIND=false）优先于自动绑核。
    if (thread_budget <= 1 || omp_get_dynamic() || std::getenv("OMP_PROC_BIND") || std::getenv("OMP_PLACES") ||
        std::getenv("GOMP_CPU_AFFINITY") || std::getenv("KMP_AFFINITY") || std::getenv("KMP_HW_SUBSET")) return 0;
    if (sched_getaffinity(0, sizeof(allowed_mask_), &allowed_mask_) != 0) return 0;

    // AsyncEngine 的构造和推理可能不在同一个线程；按执行线程的实际掩码缓存。
    static thread_local CpuTopology topology;
    if (!CPU_EQUAL(&topology.allowed, &allowed_mask_)) topology = ReadCpuTopology(allowed_mask_, "/sys");
    if (topology.preferred.empty()) return 0;
    const auto& order = auto_select_cores ? topology.preferred : topology.cpus;
    const int team_size = auto_select_cores ? std::min(thread_budget, static_cast<int>(order.size())) : thread_budget;
    if (team_size > static_cast<int>(order.size())) return 0;

    thread_bindings_.resize(team_size);
    const auto* cpus = order.data();
#pragma omp parallel num_threads(team_size)
    {
        const int rank = omp_get_thread_num();
        cpu_set_t original_mask;
        if (omp_get_num_threads() == team_size && sched_getaffinity(0, sizeof(original_mask), &original_mask) == 0 &&
            CPU_EQUAL(&original_mask, &allowed_mask_)) {
            cpu_set_t target_mask;
            CPU_ZERO(&target_mask);
            CPU_SET(cpus[rank], &target_mask);
            if (sched_setaffinity(0, sizeof(target_mask), &target_mask) == 0) {
                thread_bindings_[rank] = {static_cast<pid_t>(syscall(SYS_gettid)), cpus[rank]};
            }
        }
    }
    // 线程组缩小、已有单独绑核或绑定失败时，撤销本轮已做的修改。
    if (std::any_of(thread_bindings_.begin(), thread_bindings_.end(),
                    [](const Binding& binding) { return !binding.tid; })) {
        restore_affinity();
        return 0;
    }
    return team_size;
}

void ScopedCpuAffinity::restore_affinity() noexcept {
    // 长时间推理后线程组或外部绑核设置可能已变化，只恢复仍保持本次绑定的线程。
    for (const auto& [tid, cpu] : thread_bindings_) {
        cpu_set_t current_mask;
        if (tid > 0 && sched_getaffinity(tid, sizeof(current_mask), &current_mask) == 0 &&
            CPU_COUNT(&current_mask) == 1 && CPU_ISSET(cpu, &current_mask)) {
            sched_setaffinity(tid, sizeof(allowed_mask_), &allowed_mask_);
        }
    }
    thread_bindings_.clear();
}

#endif

} // namespace mtensor
