#pragma once

#include <limits>
#include <stdexcept>

#include "ops/common/attention_shape.h"

namespace mtensor {

// 当前 decoder 使用成对旋转的 RoPE 和 4 倍宽度的 MLP。
inline int CheckedDecoderHeads(int channels, int heads, const char* message) {
    if (channels > std::numeric_limits<int>::max() / 4 ||
        HeadWidth(channels, heads, message) % 2 != 0) {
        throw std::invalid_argument(message);
    }
    return heads;
}

}  // namespace mtensor
