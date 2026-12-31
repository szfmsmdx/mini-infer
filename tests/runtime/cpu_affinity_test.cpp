#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/runtime/cpu_affinity.h"
#include "mini_infer/core/runtime/environment.h"

namespace {

namespace fs = std::filesystem;

void CheckTopology(const fs::path& root) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    for (int cpu = 0; cpu < 8; ++cpu) {
        CPU_SET(cpu, &allowed);
        const auto path = root / "devices/system/cpu" / ("cpu" + std::to_string(cpu));
        fs::create_directories(path / "topology");
        fs::create_directories(path / "cache/index0");
        std::ofstream(path / "topology/thread_siblings_list") << (cpu < 2 ? "0-1" : std::to_string(cpu));
        std::ofstream(path / "topology/physical_package_id") << (cpu < 5 ? 1 : 0);
        std::ofstream(path / "cache/index0/level") << 3;
        std::ofstream(path / "cache/index0/shared_cpu_list") << (cpu < 3 ? "0-2" : cpu < 5 ? "3-4"
                                                                                           : "5-7");
    }
    const auto check = [&](const std::vector<int>& expected) {
        if (mtensor::ReadCpuTopology(allowed, root.string()).preferred != expected) {
            throw std::runtime_error("Unexpected default CPU order");
        }
    };
    // 最大 L3 在较小的插槽。默认取另一插槽的两个 L3，显式配置仍可跨插槽、使用 SMT。
    check({0, 2, 3, 4});
    const auto all = mtensor::ReadCpuTopology(allowed, root.string()).cpus;
    if (all != std::vector<int>{5, 6, 7, 0, 2, 3, 4, 1}) throw std::runtime_error("Unexpected explicit CPU order");
    CPU_CLR(0, &allowed);
    CPU_CLR(4, &allowed);
    check({1, 2, 3});
    CPU_CLR(3, &allowed);
    check({5, 6, 7});
    CPU_SET(3, &allowed);
    CPU_SET(4, &allowed);

    const auto devices = root / "bus/event_source/devices";
    fs::create_directories(devices / "cpu_core");
    fs::create_directories(devices / "cpu_atom");
    std::ofstream(devices / "cpu_core/cpus") << "0-2,4\n";
    std::ofstream(devices / "cpu_atom/cpus") << "3,5-7\n";
    check({1, 2, 4});
    // 分类冲突、缺失或格式错误时不排除任何可见核。
    for (const auto* invalid : {"2-3,5-7", "3,5-6", "3,7-5"}) {
        std::ofstream(devices / "cpu_atom/cpus") << invalid;
        check({1, 2, 3, 4});
    }
    fs::remove(devices / "cpu_atom/cpus");
    fs::remove(root / "devices/system/cpu/cpu2/topology/physical_package_id");
    check({5, 6, 7, 1, 2, 3, 4});
    std::ofstream(devices / "cpu_atom/cpus") << "3,5-7";
    CPU_CLR(1, &allowed);
    CPU_CLR(2, &allowed);
    CPU_CLR(4, &allowed);
    check({5, 6, 7});
}

std::vector<int> CheckTeam(int threads, const cpu_set_t& allowed, bool compact) {
    std::vector<int> cpus(threads, -1);
#pragma omp parallel num_threads(threads)
    {
        cpu_set_t mask;
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0 &&
            (compact ? CPU_COUNT(&mask) == 1 : CPU_EQUAL(&mask, &allowed))) {
            cpus[omp_get_thread_num()] = sched_getcpu();
        }
    }
    for (const int cpu : cpus) {
        if (cpu < 0 || !CPU_ISSET(cpu, &allowed)) throw std::runtime_error("Unexpected worker affinity");
    }
    return cpus;
}

} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc == 1 ? "auto" : argv[1];
    if (mode == "topology") {
        char root[] = "/tmp/mini-infer-cpu-XXXXXX";
        if (!mkdtemp(root)) return 1;
        try {
            CheckTopology(root);
        } catch (...) {
            fs::remove_all(root);
            throw;
        }
        fs::remove_all(root);
        return 0;
    }
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 77;
    const auto topology = mtensor::ReadCpuTopology(allowed, "/sys");
    if (topology.preferred.empty() || omp_get_thread_limit() < 2) return 77;
    const int before = omp_get_max_threads();
    const auto& order = mode == "auto" ? topology.preferred : topology.cpus;
    const int expected = mode == "auto" ? static_cast<int>(order.size()) : 2;
    mtensor::RuntimeConfig config;
    if (mode == "configured") config.num_threads = expected;
    struct Interrupted {};
    try {
        mtensor::ScopedEnvironment execution_env(mtensor::Device::kCPU, config);
        if (omp_get_max_threads() != expected) throw std::runtime_error("Unexpected thread budget");
        const auto cpus = CheckTeam(expected, allowed, mode != "inherit");
        if (mode == "configured") {
            mtensor::ScopedEnvironment nested_env(mtensor::Device::kCPU, {77, 1});
            if (omp_get_max_threads() != 1 || mtensor::ScopedEnvironment::default_seed() != 77) {
                throw std::runtime_error("Nested execution did not apply its configuration");
            }
        }
        if (omp_get_max_threads() != expected || mtensor::ScopedEnvironment::default_seed() != config.seed) {
            throw std::runtime_error("Outer execution configuration was not restored");
        }
        if (mode != "inherit") {
            if (!std::is_permutation(cpus.begin(), cpus.end(), order.begin())) throw std::runtime_error("Unexpected worker CPU set");
            std::set<std::string> used;
            for (const auto cpu : cpus) {
                std::string core;
                const auto path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
                if (!(std::ifstream(path + "/topology/thread_siblings_list") >> core) || !used.insert(core).second) {
                    throw std::runtime_error("Expected distinct physical cores");
                }
            }
        }
        throw Interrupted{};
    } catch (const Interrupted&) {
        // 失败的前向也必须还原调用方的线程预算和亲和性。
    }
    if (omp_get_max_threads() != before) throw std::runtime_error("Thread budget not restored");
    if (mtensor::ScopedEnvironment::is_active(mtensor::Device::kCPU)) throw std::runtime_error("Execution scope leaked");
    CheckTeam(expected, allowed, false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
