#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <sched.h>

#include "inference/cpu_placement.h"

namespace {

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
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 77;
    std::vector<std::string> core(CPU_SETSIZE), cache(CPU_SETSIZE);
    std::map<std::string, std::set<std::string>> domains;
    std::set<std::string> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        const auto path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        if (!(std::ifstream(path + "/topology/thread_siblings_list") >> core[cpu])) return 77;
        cores.insert(core[cpu]);
        for (int index = 0;; ++index) {
            const auto entry = path + "/cache/index" + std::to_string(index);
            int level;
            if (!(std::ifstream(entry + "/level") >> level)) return 77;
            if (level != 3) continue;
            if (!(std::ifstream(entry + "/shared_cpu_list") >> cache[cpu])) return 77;
            domains[cache[cpu]].insert(core[cpu]);
            break;
        }
    }
    if (cores.size() < 2 || omp_get_thread_limit() < 2) return 77;
    const std::string mode = argc == 1 ? "auto" : argv[1];
    const int before = omp_get_max_threads();
    const int expected = mode == "auto" ? static_cast<int>(cores.size() - cores.size() / 4) : 2;
    struct Interrupted {};
    try {
        mtensor::ScopedCpuPlacement scope;
        if (omp_get_max_threads() != expected) throw std::runtime_error("Unexpected thread budget");
        const auto cpus = CheckTeam(expected, allowed, mode != "inherit");
        if (mode != "inherit") {
            std::set<std::string> used;
            for (const auto cpu : cpus) {
                if (!used.insert(core[cpu]).second) throw std::runtime_error("SMT used before distinct cores");
            }
            for (const auto& domain : domains) {
                if (domain.second.size() < cpus.size()) continue;
                for (const auto cpu : cpus) {
                    if (cache[cpu] != cache[cpus.front()]) throw std::runtime_error("Unnecessary L3 split");
                }
            }
        }
        throw Interrupted{};
    } catch (const Interrupted&) {
        // 失败的前向也必须还原调用方的线程预算和亲和性。
    }
    if (omp_get_max_threads() != before) throw std::runtime_error("Thread budget not restored");
    CheckTeam(expected, allowed, false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
