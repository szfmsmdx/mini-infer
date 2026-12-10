#pragma once

#include <cstddef>
#include <functional>
#ifdef __linux__
#include <iosfwd>
#endif

#include "mini_infer/core/tensor/allocator.h"

namespace mtensor {

const Allocator& GetAllocator(Device device);
// 设备池为一次新分配保留的容量，包含对齐。
std::size_t AlignBlockSize(Device device, std::size_t bytes);
// 启动期独占设备时调用。返回池相对起点新增的保留字节峰值（在用块 + 缓存块）。
std::size_t MeasureDeviceMemoryPeak(Device device, const std::function<void()>& run);
std::size_t AvailableDeviceMemoryBytes(Device device);
#ifdef __linux__
std::size_t LimitByCgroupMemory(std::size_t available, std::istream& membership, std::istream& mounts);
#endif
void CopyBytes(void* dst, Device dst_device, const void* src, Device src_device,
               std::size_t bytes);

}  // namespace mtensor
