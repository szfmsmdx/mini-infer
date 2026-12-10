#pragma once

#include <cstddef>
#include <functional>

#include "mini_infer/core/tensor/allocator.h"

namespace mtensor {

const Allocator& GetAllocator(Device device);
// 启动期独占设备时调用。返回池相对起点新增的保留字节峰值（在用块 + 缓存块）。
std::size_t MeasureDeviceMemoryPeak(Device device, const std::function<void()>& run);
void CopyBytes(void* dst, Device dst_device, const void* src, Device src_device,
               std::size_t bytes);

}  // namespace mtensor
