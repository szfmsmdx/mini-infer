#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "mini_infer/ops/position_embedding.h"
#include "core/runtime/cuda_check.h"
#include "core/runtime/device_context.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

unsigned int Blocks(std::size_t count) {
    return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
}

template <typename T>
__global__ void RoPEKernel(const T* x, int width, int head_width, float base, bool inverse,
                           int pos_offset, const std::int32_t* positions, bool interleaved,
                           std::size_t pairs, T* output) {
    const std::size_t pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    const auto pair_in_head = pair % (head_width / 2);
    const std::size_t offset = interleaved ? pair * 2 : (pair - pair_in_head) * 2 + pair_in_head;
    const auto other = offset + (interleaved ? 1 : head_width / 2);
    const auto row = offset / width;
    const float position = positions ? static_cast<float>(positions[row]) : static_cast<float>(pos_offset + row);
    const float exponent = -static_cast<float>(2 * pair_in_head) / head_width;
    const float angle = position * powf(base, exponent);
    float sine;
    float cosine;
    sincosf(inverse ? -angle : angle, &sine, &cosine);
    const float first = x[offset];
    const float second = x[other];
    output[offset] = first * cosine - second * sine;
    output[other] = first * sine + second * cosine;
}

}  // namespace

void RoPECUDA(DeviceContext& context, const Tensor& x, int head_width, float base, bool inverse,
              int pos_offset, const Tensor& position_ids, bool interleaved, Tensor& output) {
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    const std::size_t pairs = x.numel() / 2;
    if (x.dtype() == Dtype::kBFloat16) {
        RoPEKernel<<<Blocks(pairs), kThreads, 0, context.cuda_stream()>>>(
            static_cast<const __nv_bfloat16*>(x.data_ptr()), x.size(1), head_width, base, inverse,
            pos_offset, positions, interleaved, pairs, static_cast<__nv_bfloat16*>(output.data_ptr()));
    } else {
        RoPEKernel<<<Blocks(pairs), kThreads, 0, context.cuda_stream()>>>(
            static_cast<const float*>(x.data_ptr()), x.size(1), head_width, base, inverse,
            pos_offset, positions, interleaved, pairs, static_cast<float*>(output.data_ptr()));
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
