#pragma once

#include <cstddef>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include "mini_infer/inference/model_input.h"

namespace mtensor {

// 每个线程搬 8 个连续的半精度数。K/V 的行宽可不同，按使用它们的指令选择 padding。
template <int Warps, typename T, int Keys, int Stride>
__device__ void PrefetchKV64(const T* k, const T* v, int kv_channels, int kv_head, int base,
                             T (&keys)[Keys][72], T (&values)[Keys][Stride]) {
    const auto offset = static_cast<std::size_t>(base) * kv_channels + kv_head * 64;
#pragma unroll
    for (int i = threadIdx.y * 32 + threadIdx.x; i < Keys * 8; i += Warps * 32) {
        const int pos = i / 8, channel = i % 8 * 8;
        const auto src = offset + static_cast<std::size_t>(pos) * kv_channels + channel;
        __pipeline_memcpy_async(&keys[pos][channel], k + src, 16);
        __pipeline_memcpy_async(&values[pos][channel], v + src, 16);
    }
    __pipeline_commit();
}

#if __CUDA_ARCH__ >= 800
// m16n8k16 的每个 lane 持有两行、每行两列。QK 和 PV 使用同一份寄存器布局。
template <typename T>
__device__ void AttentionMma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

template <typename T>
__device__ unsigned PackWeights(float x, float y) {
    unsigned pair;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(y), "f"(x));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(y), "f"(x));
    }
    return pair;
}
#endif

// 长序列：每个 warp 独算 16 行 Q，2 或 4 个 warp 共用 32 行 K/V。
// 每 4 个 lane 合作处理第 row、row + 8 行，分数和输出都留在寄存器。
template <int Warps, typename T>
__global__ void FlashPrefillWarp64(const T* q, const T* k, const T* v, int channels, int kv_channels,
                                   int length, T* output) {
    static_assert(Warps == 2 || Warps == 4);
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = lane / 4, pair = lane % 4;
    const int head = blockIdx.x, kv_head = head / (channels / kv_channels);
    const int start = blockIdx.y * length;
    const int tile = start + (gridDim.z - 1 - blockIdx.z) * Warps * 16;
    const int first = tile + warp * 16;
    const int end = tile + Warps * 16;
    __shared__ __align__(32) T keys[2][32][72], values[2][32][72];
    PrefetchKV64<Warps>(k, v, kv_channels, kv_head, start, keys[0], values[0]);

    const auto* query = q + static_cast<std::size_t>(first + row) * channels + head * 64;
#if __CUDA_ARCH__ >= 800
    unsigned a[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto* ptr = query + (j % 2) * 8 * static_cast<std::size_t>(channels) + i * 16 + j / 2 * 8 + pair * 2;
            a[i][j] = *reinterpret_cast<const unsigned*>(ptr);
        }
    }
#endif
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float sum[2] = {}, acc[8][4] = {};
    // FP16 先放大分子，避免较小的概率和残差过早下溢，写回时抵消。
    constexpr float weight_scale = std::is_same_v<T, __half> ? 16384.0f : 1.0f;
    for (int base = start; base < end; base += 32) {
        const int slot = (base - start) / 32 % 2;
        __pipeline_wait_prior(0);
        __syncthreads();
        if (base + 32 < end) {
            PrefetchKV64<Warps>(k, v, kv_channels, kv_head, base + 32, keys[1 - slot], values[1 - slot]);
        }
        // 整个 block 一起搬 K/V，跳过未来块的 warp 也必须先完成同步。
        if (base > first) continue;

        float scores[4][4] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#if __CUDA_ARCH__ >= 800
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto* ptr = &keys[slot][j * 8 + lane % 8][i * 16 + lane / 8 % 2 * 8];
                const unsigned addr = __cvta_generic_to_shared(ptr);
                unsigned b0, b1;
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                AttentionMma<T>(scores[j], a[i], b0, b1);
            }
#else
            for (int i = 0; i < 4; ++i) {
                const auto* x = query + (i / 2) * 8 * static_cast<std::size_t>(channels);
                const auto* y = keys[slot][j * 8 + pair * 2 + i % 2];
                for (int c = 0; c < 64; ++c) scores[j][i] += static_cast<float>(x[c]) * static_cast<float>(y[c]);
            }
#endif
        }

        // 在原始 logit 域求差，再换底；大且接近的分数不会因换底提前丢失差值。
        constexpr float log2_e = 1.44269504f;
        const auto accumulate = [&](bool masked) {
            float weights[2][8];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float peak = maximum[r];
                bool visible[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int pos = base + j / 2 * 8 + pair * 2 + j % 2;
                    visible[j] = !masked || pos <= first + row + r * 8;
                    weights[r][j] = visible[j] ? scores[j / 2][r * 2 + j % 2] * 0.125f : -CUDART_INF_F;
                    peak = fmaxf(peak, weights[r][j]);
                }
                for (int d = 2; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
                const float scale = maximum[r] == -CUDART_INF_F ? 0.0f : exp2f((maximum[r] - peak) * log2_e);
                maximum[r] = peak;
                float total = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float p = visible[j] ? exp2f((weights[r][j] - peak) * log2_e) : 0.0f;
                    total += p;
                    weights[r][j] = p * weight_scale;
                }
                sum[r] = sum[r] * scale + total;
#pragma unroll
                for (auto& tile_acc : acc) {
                    tile_acc[r * 2] *= scale;
                    tile_acc[r * 2 + 1] *= scale;
                }
            }

#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int pos = base + t * 16;
                if (masked && pos > first) continue;
#if __CUDA_ARCH__ >= 800
                // V 是行主序，转置加载为 MMA 的列主序 B。分别检查两个半字的绝对值。
                unsigned b[8][2], largest = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned addr = __cvta_generic_to_shared(&values[slot][t * 16 + lane % 16][i * 8]);
                    asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b[i][0]), "=r"(b[i][1]) : "r"(addr) : "memory");
                    largest = __vmaxu2(largest, b[i][0] & 0x7fff7fffu);
                    largest = __vmaxu2(largest, b[i][1] & 0x7fff7fffu);
                }
                // 序列长度小于 2^20。BF16 的 V 达到 2^107 时，给高位累加留出的余量不足。
                constexpr unsigned limit = std::is_same_v<T, __half> ? 0x7c00u : 0x7500u;
                bool scalar = (largest >> 16) >= limit || (largest & 0xffffu) >= limit;
                if constexpr (std::is_same_v<T, __half>) {
                    // 放大后仍小于 FP16 最小正规数的概率，直接用 FP32 乘。
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        scalar |= weights[0][t * 4 + j] < 0x1p-14f || weights[1][t * 4 + j] < 0x1p-14f;
                    }
                }
                if ((!masked || pos < first) && !__any_sync(0xffffffff, scalar)) {
                    // 把 FP32 权重拆成高位和舍入残差，分别与同一份 V 相乘，累加到 FP32。
                    unsigned hi[4], lo[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const auto* p = &weights[i % 2][t * 4 + i / 2 * 2];
                        hi[i] = PackWeights<T>(p[0], p[1]);
                        lo[i] = PackWeights<T>(p[0] - static_cast<float>(T(p[0])), p[1] - static_cast<float>(T(p[1])));
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        AttentionMma<T>(acc[i], hi, b[i][0], b[i][1]);
                        AttentionMma<T>(acc[i], lo, b[i][0], b[i][1]);
                    }
                    continue;
                }
#endif
                // 对角块逐列判可见性，避免 0 × NaN。非有限 V 也不能拆成两次乘法。
#pragma unroll
                for (int j = 0; j < 16; ++j) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float p = __shfl_sync(0xffffffff, weights[r][t * 4 + j / 8 * 2 + j % 2], j / 2 % 4, 4);
                        if (pos + j > first + row + r * 8) continue;
#pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int channel = c / 2 * 8 + pair * 2 + c % 2;
                            acc[c / 2][r * 2 + c % 2] += p * static_cast<float>(values[slot][t * 16 + j][channel]);
                        }
                    }
                }
            }
        };
        if (first - base >= 32) {
            accumulate(false);
        } else {
            accumulate(true);
        }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        for (int d = 2; d; d /= 2) sum[r] += __shfl_xor_sync(0xffffffff, sum[r], d);
        auto* out = output + static_cast<std::size_t>(first + row + r * 8) * channels + head * 64;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            out[c / 2 * 8 + pair * 2 + c % 2] = static_cast<T>(acc[c / 2][r * 2 + c % 2] / (sum[r] * weight_scale));
        }
    }
}

// 每个 block 处理一个头的 16 行 Q。等长请求按 (头, 请求, Q 块) 排布，
// 先发最靠后的 Q 块，让可见 KV 最多的块先算。变长拼批按行查请求边界。
template <int Keys, int Warps, bool Ragged, typename T>
__global__ void FlashPrefill64(const T* q, const T* k, const T* v, const BlockQuery* rows,
                               int channels, int kv_channels, int length, T* output) {
    static_assert(Keys % 16 == 0 && Keys / 16 <= Warps);
    static_assert(Warps == 2 || Warps == 4);
    static_assert(!Ragged || (Keys == 16 && Warps == 4));
    // 8 个线程合作计算一行。两 warp 时每组算两行，复用同一份 V。
    constexpr int lanes = 8, group_rows = 4 / Warps, row_step = 16 / group_rows;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = (warp * 32 + lane) / lanes, col = lane % lanes;
    const int head = Ragged ? blockIdx.y : blockIdx.x;
    const int kv_head = head / (channels / kv_channels);
    const int tile = Ragged ? (gridDim.x - 1 - blockIdx.x) * 16
                            : blockIdx.y * length + (gridDim.z - 1 - blockIdx.z) * 16;
    // 尾块不足 16 行时向前借行做 WMMA，只写回从 tile 开始的新行。
    const int first = Ragged ? min(tile, length - 16) : tile;
    const int token = first + row;
    int start = Ragged ? 0 : blockIdx.y * length;
    int begin = start, last_begin = start;
    if constexpr (Ragged) {
        // 借来的 Q 可能属于上一条长请求，从首个实际输出行定位 KV 起点。
        start = (tile - static_cast<int>(rows[tile].position)) / 16 * 16;
        begin = token - static_cast<int>(rows[token].position);
        // 请求起点单调递增。末行也能看到整个 KV 块时，才可统一跳过左侧掩码。
        last_begin = first + 15 - static_cast<int>(rows[first + 15].position);
    }

    // 两份 K/V 保留输入精度。K 每行多留 8 列，错开 WMMA 读取的 bank。
    constexpr int key_stride = 72, score_stride = Keys + lanes;
    __shared__ __align__(32) T keys[2][Keys][key_stride];
    __shared__ __align__(16) T values[2][Keys][64];
    __shared__ __align__(32) float scores[16][score_stride];
    float maximum[group_rows], sum[group_rows] = {}, acc[group_rows][64 / lanes] = {};
#pragma unroll
    for (float& m : maximum) m = -CUDART_INF_F;

    // 尾块向前借行，保证整块读不越界。
    const auto prefetch = [&](int block) {
        const int base = Ragged ? min(block * Keys, first) : block * Keys;
        PrefetchKV64<Warps>(k, v, kv_channels, kv_head, base, keys[block & 1], values[block & 1]);
    };
    prefetch(start / Keys);

    // 每个 QK warp 负责 16 列分数，Q 常驻寄存器，跨 KV 块复用。
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> query_tiles[4];
    if (warp < Keys / 16) {
        const auto* ptr = q + static_cast<std::size_t>(first) * channels + head * 64;
#pragma unroll
        for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(query_tiles[i], ptr + 16 * i, channels);
    }
#endif

    for (int block = start / Keys; block <= tile / Keys; ++block) {
        // 等本块就绪且所有 warp 已读完上一块，再复用另一份缓冲区预取下一块。
        __pipeline_wait_prior(0);
        __syncthreads();
        if (block < tile / Keys) prefetch(block + 1);
        if (warp < Keys / 16) {
            const auto* key = &keys[block & 1][warp * 16][0];
#if __CUDA_ARCH__ >= 800
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dots;
            wmma::fill_fragment(dots, 0.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
                wmma::load_matrix_sync(b, key + i * 16, key_stride);
                wmma::mma_sync(dots, query_tiles[i], b, dots);
            }
            wmma::store_matrix_sync(&scores[0][warp * 16], dots, score_stride, wmma::mem_row_major);
#else
            for (int i = lane; i < 256; i += 32) {
                const auto* x = q + static_cast<std::size_t>(first + i / 16) * channels + head * 64;
                const auto* y = key + (i % 16) * key_stride;
                float dot = 0.0f;
                for (int j = 0; j < 64; ++j) dot += static_cast<float>(x[j]) * static_cast<float>(y[j]);
                scores[i / 16][warp * 16 + i % 16] = dot;
            }
#endif
        }
        __syncthreads();

        // K/V 向前借来的列已在上轮累计，不能再计入 softmax。
        const int base = Ragged ? min(block * Keys, first) : block * Keys;
        const int left = Ragged ? max(begin, block * Keys) : start;
        const auto accumulate = [&](bool masked) {
            float weights[group_rows][Keys / lanes];
#pragma unroll
            for (int r = 0; r < group_rows; ++r) {
                const int q_row = row + r * row_step;
                bool visible[Keys / lanes];
                float peak = maximum[r];
#pragma unroll
                for (int j = 0; j < Keys / lanes; ++j) {
                    const int pos = base + col + j * lanes;
                    visible[j] = !masked || ((!Ragged || pos >= left) && pos <= first + q_row);
                    weights[r][j] = visible[j] ? scores[q_row][col + j * lanes] * 0.125f : -CUDART_INF_F;
                    peak = fmaxf(peak, weights[r][j]);
                }
                for (int d = lanes / 2; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
                const float scale = maximum[r] == -CUDART_INF_F ? 0.0f : expf(maximum[r] - peak);
                maximum[r] = peak;
                float total = 0.0f;
#pragma unroll
                for (int j = 0; j < Keys / lanes; ++j) {
                    weights[r][j] = visible[j] ? expf(weights[r][j] - peak) : 0.0f;
                    total += weights[r][j];
                }
                sum[r] = sum[r] * scale + total;
#pragma unroll
                for (float& x : acc[r]) x *= scale;
            }

            // 屏蔽列不做乘法，避免其他请求或未来位置的 NaN 传入输出。
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                float p[group_rows];
#pragma unroll
                for (int r = 0; r < group_rows; ++r) {
                    p[r] = __shfl_sync(0xffffffff, weights[r][j / lanes], j % lanes, lanes);
                }
#pragma unroll
                for (int c = 0; c < 64 / lanes; ++c) {
                    const int channel = (c / 4 * lanes + col) * 4 + c % 4;
                    const float value = static_cast<float>(values[block & 1][j][channel]);
#pragma unroll
                    for (int r = 0; r < group_rows; ++r) {
                        const int pos = base + j;
                        if (masked && ((Ragged && pos < left) || pos > token + r * row_step)) continue;
                        acc[r][c] += p[r] * value;
                    }
                }
            }
        };
        if (base >= last_begin && first - base >= Keys) {
            accumulate(false);
        } else {
            accumulate(true);
        }
    }

    // 每组共享同一行最大值，分母只需在最后跨线程求和一次。
#pragma unroll
    for (int r = 0; r < group_rows; ++r) {
        for (int d = lanes / 2; d; d /= 2) sum[r] += __shfl_xor_sync(0xffffffff, sum[r], d);
        const int pos = token + r * row_step;
        if (pos < tile) continue;
        auto* out = output + static_cast<std::size_t>(pos) * channels + head * 64;
#pragma unroll
        for (int c = 0; c < 64 / lanes; ++c) {
            out[(c / 4 * lanes + col) * 4 + c % 4] = static_cast<T>(acc[r][c] / sum[r]);
        }
    }
}

}  // namespace mtensor
