#pragma once

#include <algorithm>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 每个后端按线程保留最近一张表。Q/K、各层和两种配对方式共用。
struct RoPECache {
    float base = 0.0f;
    Tensor table; // [位置, 头宽]，每行依次存放各通道对的 (cos, sin)。

    bool matches(int head_width, float theta) const {
        return base == theta && !table.empty() && table.size(1) == head_width;
    }

    // 最多缓存 2048 行、512 KiB，表外位置按原公式计算。
    static int capacity(int head_width) {
        constexpr int max_elements = 512 * 1024 / sizeof(float);
        return std::min(2048, max_elements / head_width);
    }
};

}  // namespace mtensor
