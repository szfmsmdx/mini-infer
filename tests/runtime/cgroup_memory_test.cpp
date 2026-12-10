#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "core/runtime/memory.h"

namespace {
namespace fs = std::filesystem;

void Check(const fs::path& directory) {
    const auto mount = directory / "memory mount";
    const auto leaf = mount / "worker";
    fs::create_directories(leaf);
    auto mount_field = mount.string();
    mount_field.replace(mount_field.find(' '), 1, "\\040");
    const auto check = [&](const char* membership, const std::string& mountinfo, std::size_t expected) {
        std::istringstream groups(membership), mounts(mountinfo);
        if (mtensor::LimitByCgroupMemory(1000, groups, mounts) != expected) {
            throw std::runtime_error("unexpected cgroup headroom for " + std::string(membership));
        }
    };
    const auto v2 = "21 1 0:4 /service " + mount_field + " rw shared:1 - cgroup2 cgroup rw\n";
    std::ofstream(leaf / "memory.max") << "max";
    std::ofstream(mount / "memory.max") << 900;
    std::ofstream(mount / "memory.current") << 800;
    check("0::/service/worker", v2, 100); // 父组还承载其他进程。
    std::ofstream(leaf / "memory.max") << 200;
    std::ofstream(leaf / "memory.current") << 150;
    check("0::/service/worker", v2, 50);
    std::ofstream(leaf / "memory.current") << 250;
    check("0::/service/worker", v2, 0);
    std::ofstream(mount / "cgroup.procs") << getpid();
    check("0::/", v2, 100); // 容器内的根对应挂载的子树。
    std::ofstream(mount / "memory.max") << "max";
    check("0::/", v2, 1000);

    const auto v1 = "22 1 0:5 /service " + mount_field + " rw - cgroup cgroup rw,memory\n";
    const auto hybrid = "0::/\n2:cpu:/elsewhere\n3:memory:/service/worker";
    std::ofstream(leaf / "memory.limit_in_bytes") << 500;
    std::ofstream(leaf / "memory.usage_in_bytes") << 200;
    std::ofstream(mount / "memory.limit_in_bytes") << 750;
    std::ofstream(mount / "memory.usage_in_bytes") << 675;
    std::ofstream(mount / "memory.use_hierarchy") << 1;
    check(hybrid, v1, 75);
    std::ofstream(mount / "memory.use_hierarchy") << 0;
    check(hybrid, v1, 300);
    check("2:cpu:/elsewhere", v1, 1000);
}
} // namespace

int main() {
    char pattern[] = "/tmp/mini-infer-cgroup-XXXXXX";
    if (!mkdtemp(pattern)) return 1;
    int status = 0;
    try {
        Check(pattern);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    std::filesystem::remove_all(pattern);
    return status;
}
