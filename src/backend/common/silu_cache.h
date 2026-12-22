#pragma once

#include <array>
#include <cstdint>

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

// 按 BF16 原始编码索引，全部 65536 个结果共占 128 KiB。
struct SiluCache {
    std::array<std::uint16_t, 1u << 16> table{};

    BFloat16 lookup(BFloat16 value) const {
        return BFloat16::from_bits(table[value.bits]);
    }
};

}  // namespace mtensor
