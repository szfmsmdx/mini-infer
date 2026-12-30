#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 调用方已校验输入 [M,K] 和两份权重的逻辑形状 [N,K]。融合内核只支持 CUDA 二维矩阵。
inline bool CanFuseGateUpSwiGLU(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight) {
    if (x.device() != Device::kCUDA || x.dtype() != Dtype::kBFloat16) return false;

    // CUDA 沿 K 每次读 8 个 BF16，向量偏移还要能覆盖相隔 8 行的两次读取。
    const int m = x.size(0), k = x.size(1), n = gate_weight.size(0);
    const auto aligned = [k](const Tensor& t) {
        // 单行视图的 is_contiguous() 会忽略行步幅，可能和 matmul 选用不同的归约路径。
        const auto stride = t.stride();
        return stride[0] == static_cast<std::size_t>(k) && stride[1] == 1 &&
               reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    return m > 0 && m <= 48 * 65535 && n > 0 && n % 16 == 0 && k >= 64 && k % 32 == 0 &&
           static_cast<std::size_t>(std::max(m, 9)) * (k / 8) <= std::numeric_limits<int>::max() &&
           aligned(x) && aligned(gate_weight) && aligned(up_weight);
}

} // namespace mtensor
