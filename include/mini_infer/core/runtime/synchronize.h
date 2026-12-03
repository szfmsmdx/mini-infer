#pragma once

#include "mini_infer/core/tensor/device.h"

namespace mtensor {

// CPU 直接返回。CUDA 等待框架默认 stream 上已提交的操作。
void Synchronize(Device device);

} // namespace mtensor
