#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "mini_infer/ops/position_embedding.h"
#include "backend/common/rope_cache.h"
#include "backend/dispatch.h"
#include "core/runtime/cuda_check.h"
#include "core/runtime/device_context.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

__global__ void BuildRoPETableKernel(float2* table, int head_width, float base, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int per_head = head_width / 2;
    const float exponent = -static_cast<float>(2 * (i % per_head)) / head_width;
    const float angle = static_cast<float>(i / per_head) * powf(base, exponent);
    float2 rotation;
    sincosf(angle, &rotation.y, &rotation.x);
    table[i] = rotation;
}

Tensor BuildRoPETable(int head_width, float base, cudaStream_t stream) {
    const int rows = RoPECache::capacity(head_width);
    if (rows == 0) return {};

    Tensor table({rows, head_width}, Dtype::kFloat32, Device::kCUDA);
    const int pairs = rows * head_width / 2;
    const int blocks = (pairs + kThreads - 1) / kThreads;
    BuildRoPETableKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<float2*>(table.data_ptr()), head_width, base, pairs);
    CUDA_CHECK(cudaGetLastError());
    return table;
}

struct RoPEMatrix {
    const void* input;
    void* output;
    int width;
};

template <typename T>
__global__ void ApplyRoPEKernel(RoPEMatrix q, RoPEMatrix k, int rows, const std::int32_t* positions,
                                RoPEParams params, const float2* table, int cached_rows) {
    const auto row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= static_cast<unsigned int>(rows)) return;
    const std::int64_t pos = positions ? positions[row] : static_cast<std::int64_t>(row) + params.pos_offset;
    const int per_head = params.head_width / 2;
    const auto* cached = pos >= 0 && pos < cached_rows ? table + pos * per_head : nullptr;

    // 只拼接通道对的编号，Q/K 各自读写原矩阵。单输入时 K 的宽度为 0。
    const unsigned int q_pairs = q.width / 2;
    const unsigned int pairs = q_pairs + k.width / 2;
    for (auto i = blockIdx.y * blockDim.x + threadIdx.x; i < pairs; i += gridDim.y * blockDim.x) {
        const bool is_key = i >= q_pairs;
        const auto matrix = is_key ? k : q;
        const int pair = static_cast<int>(is_key ? i - q_pairs : i);
        const int channel = pair % per_head;
        const auto row_offset = static_cast<std::size_t>(row) * matrix.width;
        const auto offset = row_offset + (params.interleaved ? 2 * pair : 2 * pair - channel);
        const auto other = offset + (params.interleaved ? 1 : per_head);
        float sine, cosine;
        if (cached) {
            const auto rotation = cached[channel];
            cosine = rotation.x;
            sine = params.inverse ? -rotation.y : rotation.y;
        } else {
            const float exponent = -static_cast<float>(2 * channel) / params.head_width;
            const float angle = static_cast<float>(pos) * powf(params.base, exponent);
            sincosf(params.inverse ? -angle : angle, &sine, &cosine);
        }
        const auto* input = static_cast<const T*>(matrix.input);
        auto* output = static_cast<T*>(matrix.output);
        const float first = input[offset];
        const float second = input[other];
        output[offset] = first * cosine - second * sine;
        output[other] = first * sine + second * cosine;
    }
}

}  // namespace

void RoPECUDA(DeviceContext& context, const Tensor& q, const Tensor* k, const Tensor& position_ids,
              const RoPEParams& params, Tensor& q_out, Tensor* k_out) {
    static thread_local RoPECache cache;
    if (!cache.matches(params.head_width, params.base)) {
        cache = {params.base, BuildRoPETable(params.head_width, params.base, context.cuda_stream())};
    }

    const auto* table = static_cast<const float2*>(cache.table.data_ptr());
    const int cached_rows = cache.table.empty() ? 0 : cache.table.size(0);
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    const RoPEMatrix query{q.data_ptr(), q_out.data_ptr(), q.size(1)};
    RoPEMatrix key{};
    if (k) key = {k->data_ptr(), k_out->data_ptr(), k->size(1)};

    // x 维覆盖同一 token 的通道对，窄矩阵用 y 维合并多行。
    const int rows = q.size(0);
    const int pairs = query.width / 2 + key.width / 2;
    const int columns = std::min(pairs, 512);
    const dim3 block(columns, std::max(1u, kThreads / columns));
    const dim3 grid((rows - 1) / block.y + 1, std::min(65535, (pairs - 1) / columns + 1));
    if (q.dtype() == Dtype::kBFloat16) {
        ApplyRoPEKernel<__nv_bfloat16><<<grid, block, 0, context.cuda_stream()>>>(
            query, key, rows, positions, params, table, cached_rows);
    } else {
        ApplyRoPEKernel<float><<<grid, block, 0, context.cuda_stream()>>>(
            query, key, rows, positions, params, table, cached_rows);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
