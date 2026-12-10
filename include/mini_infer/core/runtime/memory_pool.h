#pragma once

#include <cstddef>

namespace mtensor {

struct MemoryPoolStats {
    std::size_t allocated_bytes = 0;  // 在用块的总容量
    std::size_t cached_bytes = 0;     // 池中空闲待复用的字节数
    std::size_t allocations = 0;      // 累计分配请求次数
    std::size_t cache_hits = 0;       // 从缓存取块、无需向后端重新分配的次数
};

void EmptyCPUCache();
MemoryPoolStats GetCPUMemoryStats();

using CUDAMemoryStats = MemoryPoolStats;
void EmptyCUDACache();
CUDAMemoryStats GetCUDAMemoryStats();

}  // namespace mtensor
