#ifdef __linux__
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "core/runtime/memory.h"

namespace mtensor {
namespace {
namespace fs = std::filesystem;

bool HasMemoryController(const std::string& options) {
    return ("," + options + ",").find(",memory,") != std::string::npos;
}

// mountinfo 用八进制转义空格、制表符、换行和反斜杠。
fs::path MountPath(const std::string& field) {
    std::string path;
    for (std::size_t i = 0; i < field.size(); ++i) {
        if (field[i] == '\\' && i + 3 < field.size() && field.find_first_not_of("01234567", i + 1) >= i + 4) {
            path += static_cast<char>((field[i + 1] - '0') * 64 + (field[i + 2] - '0') * 8 + field[i + 3] - '0');
            i += 3;
        } else {
            path += field[i];
        }
    }
    return path;
}

bool ContainsSelf(const fs::path& directory) {
    std::ifstream processes(directory / "cgroup.procs");
    for (int pid; processes >> pid;) {
        if (pid == getpid()) return true;
    }
    return false;
}

fs::path MountedGroup(const fs::path& group, const fs::path& root, const fs::path& mount) {
    if (!group.is_absolute()) return {};
    const auto relative = group.lexically_relative(root);
    if (relative == ".") return mount;
    if (!relative.empty() && *relative.begin() != "..") return mount / relative;
    // 容器的 cgroup 路径可能相对私有命名空间。只使用确实包含本进程的挂载。
    const auto local = (mount / group.relative_path()).lexically_normal();
    const auto suffix = local.lexically_relative(mount);
    if (!suffix.empty() && *suffix.begin() != ".." && ContainsSelf(local)) return local;
    if (local != mount && ContainsSelf(mount)) return mount;
    return {};
}

} // namespace

std::size_t LimitByCgroupMemory(std::size_t available, std::istream& membership, std::istream& mounts) {
    fs::path unified_group, memory_group;
    std::string line;
    while (std::getline(membership, line)) {
        std::istringstream entry(line);
        std::string id, controllers, path;
        if (!std::getline(entry, id, ':') || !std::getline(entry, controllers, ':') || !std::getline(entry, path)) continue;
        if (id == "0" && controllers.empty())
            unified_group = path;
        else if (HasMemoryController(controllers))
            memory_group = path;
    }

    while (std::getline(mounts, line)) {
        const auto separator = line.find(" - ");
        if (separator == std::string::npos) continue;
        std::istringstream filesystem(line.substr(separator + 3));
        std::string type, source, options;
        filesystem >> type >> source >> options;
        const bool v2 = type == "cgroup2";
        if (!v2 && (type != "cgroup" || !HasMemoryController(options))) continue;
        std::istringstream fields(line.substr(0, separator));
        std::string ignored, root_field, mount_field;
        if (!(fields >> ignored >> ignored >> ignored >> root_field >> mount_field)) continue;
        const auto mount = MountPath(mount_field);
        const auto leaf = MountedGroup(v2 ? unified_group : memory_group, MountPath(root_field), mount);
        if (leaf.empty()) continue;
        for (auto dir = leaf;; dir = dir.parent_path()) {
            int hierarchical = 1;
            if (!v2 && dir != leaf) std::ifstream(dir / "memory.use_hierarchy") >> hierarchical;
            std::uint64_t limit, used;
            // v2 的 max 和没有 memory 控制器的层级都没有数值上限。
            if (hierarchical && (std::ifstream(dir / (v2 ? "memory.max" : "memory.limit_in_bytes")) >> limit)) {
                if (!(std::ifstream(dir / (v2 ? "memory.current" : "memory.usage_in_bytes")) >> used)) {
                    throw std::runtime_error("Cannot read cgroup memory usage: " + dir.string());
                }
                const auto remaining = used < limit ? limit - used : 0;
                if (remaining < available) available = static_cast<std::size_t>(remaining);
            }
            if (dir == mount) break;
        }
    }
    return available;
}

} // namespace mtensor
#endif
