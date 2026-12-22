#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include "mini_infer/inference/model_input.h"

namespace mtensor {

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

    // 每个线程异步搬 8 个半精度元素。尾块向前借行，保证整块读不越界。
    const auto prefetch = [&](int block) {
        const int base = Ragged ? min(block * Keys, first) : block * Keys;
        const auto offset = static_cast<std::size_t>(base) * kv_channels + kv_head * 64;
#pragma unroll
        for (int i = warp * 32 + lane; i < Keys * 8; i += Warps * 32) {
            const int pos = i / 8, channel = i % 8 * 8;
            const auto src = offset + static_cast<std::size_t>(pos) * kv_channels + channel;
            __pipeline_memcpy_async(&keys[block & 1][pos][channel], k + src, 16);
            __pipeline_memcpy_async(&values[block & 1][pos][channel], v + src, 16);
        }
        __pipeline_commit();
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
