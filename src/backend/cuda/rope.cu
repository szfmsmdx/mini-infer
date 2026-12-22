#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "mini_infer/ops/position_embedding.h"
#include "backend/common/rope_cache.h"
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

template <typename T>
__global__ void RoPEKernel(const T* x, int rows, int width, int head_width, float base, bool inverse,
                           int pos_offset, const std::int32_t* positions, bool interleaved,
                           const float2* table, int cached_rows, T* output) {
    const auto row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= static_cast<unsigned int>(rows)) return;
    const std::int64_t pos = positions ? positions[row] : static_cast<std::int64_t>(row) + pos_offset;
    const int per_head = head_width / 2;
    const auto* cached = pos >= 0 && pos < cached_rows ? table + pos * per_head : nullptr;
    const auto row_offset = static_cast<std::size_t>(row) * width;
    for (int pair = blockIdx.y * blockDim.x + threadIdx.x; pair < width / 2; pair += gridDim.y * blockDim.x) {
        const int channel = pair % per_head;
        const auto offset = row_offset + (interleaved ? 2 * pair : 2 * pair - channel);
        const auto other = offset + (interleaved ? 1 : per_head);
        float sine, cosine;
        if (cached) {
            const auto rotation = cached[channel];
            cosine = rotation.x;
            sine = inverse ? -rotation.y : rotation.y;
        } else {
            const float exponent = -static_cast<float>(2 * channel) / head_width;
            const float angle = static_cast<float>(pos) * powf(base, exponent);
            sincosf(inverse ? -angle : angle, &sine, &cosine);
        }
        const float first = x[offset];
        const float second = x[other];
        output[offset] = first * cosine - second * sine;
        output[other] = first * sine + second * cosine;
    }
}

}  // namespace

void RoPECUDA(DeviceContext& context, const Tensor& x, int head_width, float base, bool inverse,
              int pos_offset, const Tensor& position_ids, bool interleaved, Tensor& output) {
    static thread_local RoPECache cache;
    if (!cache.matches(head_width, base)) {
        cache = {base, BuildRoPETable(head_width, base, context.cuda_stream())};
    }

    const auto* table = static_cast<const float2*>(cache.table.data_ptr());
    const int cached_rows = cache.table.empty() ? 0 : cache.table.size(0);
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    // x 维覆盖同一 token 的通道对，一行只需查一个位置；窄矩阵用 y 维合并多行。
    const int rows = x.size(0), width = x.size(1);
    const int columns = std::min(width / 2, 512);
    const dim3 block(columns, std::max(1u, kThreads / columns));
    const dim3 grid((rows - 1) / block.y + 1, std::min(65535, (width / 2 - 1) / columns + 1));
    if (x.dtype() == Dtype::kBFloat16) {
        RoPEKernel<<<grid, block, 0, context.cuda_stream()>>>(
            static_cast<const __nv_bfloat16*>(x.data_ptr()), rows, width, head_width, base, inverse,
            pos_offset, positions, interleaved, table, cached_rows, static_cast<__nv_bfloat16*>(output.data_ptr()));
    } else {
        RoPEKernel<<<grid, block, 0, context.cuda_stream()>>>(
            static_cast<const float*>(x.data_ptr()), rows, width, head_width, base, inverse,
            pos_offset, positions, interleaved, table, cached_rows, static_cast<float*>(output.data_ptr()));
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
