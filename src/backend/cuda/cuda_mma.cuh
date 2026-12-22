#pragma once

#include <cuda_runtime.h>

namespace mtensor {

#if __CUDA_ARCH__ >= 800
// 16 列权重 × 8 行输入，沿 K 连做两次 16 项 BF16 MMA，累加到 FP32。
__device__ __forceinline__ void MmaBF16(float (&s)[4], uint4 lo, uint4 hi, uint4 v) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
        : "r"(lo.x), "r"(hi.x), "r"(lo.y), "r"(hi.y), "r"(v.x), "r"(v.y));
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
        : "r"(lo.z), "r"(hi.z), "r"(lo.w), "r"(hi.w), "r"(v.z), "r"(v.w));
}
#endif

}  // namespace mtensor
