#ifdef __linux__
#include <fstream>
#include <set>
#include <unistd.h>
#endif

#include "core/runtime/cpu_info.h"

namespace mtensor::cpu {

CpuCache GetCpuCache() {
#if defined(__linux__) && defined(_SC_LEVEL1_DCACHE_SIZE) && defined(_SC_LEVEL2_CACHE_SIZE)
    static const CpuCache cache = [] {
        const long l1 = sysconf(_SC_LEVEL1_DCACHE_SIZE);
        const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
        return CpuCache{l1 > 0 ? static_cast<std::size_t>(l1) : 0, l2 > 0 ? static_cast<std::size_t>(l2) : 0};
    }();
    return cache;
#else
    return {};
#endif
}

#ifdef __linux__
namespace {

bool ReadCpuList(const std::string& path, cpu_set_t& cpus) {
    std::ifstream input(path);
    CPU_ZERO(&cpus);
    for (;;) {
        int first;
        if (!(input >> first) || first < 0) return false;
        int last = first;
        if (input.peek() == '-') {
            input.get();
            if (!(input >> last) || last < first) return false;
        }
        for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) CPU_SET(cpu, &cpus);
        input >> std::ws;
        if (input.eof()) return true;
        if (input.get() != ',') return false;
    }
}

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

} // namespace

std::vector<PhysicalCore> ReadPhysicalCores(const cpu_set_t& allowed, const std::string& sysfs,
                                            std::vector<int>& siblings) {
    std::set<std::string> seen;
    std::vector<PhysicalCore> cores;
    siblings.clear();
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        const auto path = sysfs + "/devices/system/cpu/cpu" + std::to_string(cpu);
        std::string core;
        if (!(std::ifstream(path + "/topology/thread_siblings_list") >> core)) return {};
        // 先过滤可用 CPU。同一物理核可能只有第二个硬件线程对容器可见。
        if (!seen.insert(core).second) {
            siblings.push_back(cpu);
            continue;
        }
        const auto cache = SharedL3(path);
        if (cache.empty()) return {};
        int package;
        if (!(std::ifstream(path + "/topology/physical_package_id") >> package) || package < 0) package = -1;
        cores.push_back({cpu, package, cache});
    }
    // 仅在两类 PMU 的 CPU 列表能唯一识别每个可见核时优先性能核。
    const auto devices = sysfs + "/bus/event_source/devices/";
    cpu_set_t performance, efficiency;
    if (ReadCpuList(devices + "cpu_core/cpus", performance) && ReadCpuList(devices + "cpu_atom/cpus", efficiency)) {
        cpu_set_t classified;
        CPU_XOR(&classified, &performance, &efficiency);
        CPU_AND(&classified, &classified, &allowed);
        if (CPU_EQUAL(&classified, &allowed)) {
            for (auto& core : cores) core.efficiency = CPU_ISSET(core.cpu, &efficiency);
        }
    }
    return cores;
}
#endif

} // namespace mtensor::cpu
