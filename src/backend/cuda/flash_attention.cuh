#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
    static_assert(Keys % 16 == 0 && Keys / 16 <= Warps / 2);
    static_assert(!Ragged || Keys == 16);
    constexpr int lanes = Warps * 32 / 16;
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

    __shared__ __align__(16) float values[Keys][64];
    // 相邻行错开一个归约组，避免读分数时的 shared memory bank 冲突。
    constexpr int stride = Keys + lanes;
    __shared__ __align__(32) float scores[16][stride];
    float maximum = -CUDART_INF_F, sum = 0.0f, acc[64 / lanes] = {};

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
        if (block > start / Keys) __syncthreads();
        // K/V 尾块也向前借行；重叠的列已在上轮累加，不能再计入 softmax。
        const int base = Ragged ? min(block * Keys, first) : block * Keys;
        const int left = Ragged ? max(begin, block * Keys) : start;
        const auto offset = static_cast<std::size_t>(base) * kv_channels + kv_head * 64;
        if (warp < Keys / 16 && warp * 16 <= first - base) {
            const auto* key = k + offset + static_cast<std::size_t>(warp * 16) * kv_channels;
#if __CUDA_ARCH__ >= 800
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dots;
            wmma::fill_fragment(dots, 0.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
                wmma::load_matrix_sync(b, key + i * 16, kv_channels);
                wmma::mma_sync(dots, query_tiles[i], b, dots);
            }
            wmma::store_matrix_sync(&scores[0][warp * 16], dots, stride, wmma::mem_row_major);
#else
            for (int i = lane; i < 256; i += 32) {
                const auto* x = q + static_cast<std::size_t>(first + i / 16) * channels + head * 64;
                const auto* y = key + static_cast<std::size_t>(i % 16) * kv_channels;
                float dot = 0.0f;
                for (int j = 0; j < 64; ++j) dot += static_cast<float>(x[j]) * static_cast<float>(y[j]);
                scores[i / 16][warp * 16 + i % 16] = dot;
            }
#endif
        }

        // 后半组 warp 同时搬 V；每个线程一次读取 4 个连续元素。
        constexpr int loaders = Warps / 2;
        if (warp >= loaders) {
            struct alignas(8) Pack { T data[4]; };
#pragma unroll
            for (int i = 0; i < Keys / (2 * loaders); ++i) {
                const int pos = (i * loaders + warp - loaders) * 2 + lane / 16;
                const int channel = (lane % 16) * 4;
                const auto* ptr = v + offset + static_cast<std::size_t>(pos) * kv_channels + channel;
                const auto pack = *reinterpret_cast<const Pack*>(ptr);
#pragma unroll
                for (int j = 0; j < 4; ++j) values[pos][channel + j] = static_cast<float>(pack.data[j]);
            }
        }
        __syncthreads();

        // 每组线程归约一行。在线 softmax 和 PV 均用 FP32。
        float weights[Keys / lanes];
        bool visible[Keys / lanes];
        float peak = maximum;
#pragma unroll
        for (int j = 0; j < Keys / lanes; ++j) {
            const int pos = base + col + j * lanes;
            visible[j] = (!Ragged || pos >= left) && pos <= token;
            weights[j] = visible[j] ? scores[row][col + j * lanes] * 0.125f : -CUDART_INF_F;
            peak = fmaxf(peak, weights[j]);
        }
        for (int d = lanes / 2; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        const float scale = maximum == -CUDART_INF_F ? 0.0f : expf(maximum - peak);
        float total = 0.0f;
#pragma unroll
        for (int j = 0; j < Keys / lanes; ++j) {
            weights[j] = visible[j] ? expf(weights[j] - peak) : 0.0f;
            total += weights[j];
        }
        for (int d = lanes / 2; d; d /= 2) total += __shfl_xor_sync(0xffffffff, total, d);
        sum = sum * scale + total;
        maximum = peak;
#pragma unroll
        for (float& x : acc) x *= scale;

        // 每个线程累加连续 4 列，下一组跨过同一行的其他线程。
        // 完全可见的块去掉逐列分支。边界块必须跳过被屏蔽的 V，避免 0 * NaN。
        const auto accumulate = [&](bool masked) {
#pragma unroll
            for (int j = 0; j < Keys; ++j) {
                const float p = __shfl_sync(0xffffffff, weights[j / lanes], j % lanes, lanes);
                if (masked && ((Ragged && base + j < left) || base + j > token)) continue;
#pragma unroll
                for (int c = 0; c < 64 / lanes; ++c) {
                    acc[c] += p * values[j][(c / 4 * lanes + col) * 4 + c % 4];
                }
            }
        };
        if (base >= last_begin && first - base >= Keys) {
            accumulate(false);
        } else {
            accumulate(true);
        }
    }

    if (token < tile) return;
    auto* out = output + static_cast<std::size_t>(token) * channels + head * 64;
#pragma unroll
    for (int c = 0; c < 64 / lanes; ++c) {
        out[(c / 4 * lanes + col) * 4 + c % 4] = static_cast<T>(acc[c] / sum);
    }
}

}  // namespace mtensor
