#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "mini_infer/ops/position_embedding.h"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

unsigned int Blocks(std::size_t count) {
    return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
}

template <typename T>
__global__ void RoPEKernel(const T* x, int width, int head_width, float base, bool inverse,
                           int pos_offset, bool interleaved, std::size_t pairs, T* output) {
    const std::size_t pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    const auto pair_in_head = pair % (head_width / 2);
    const std::size_t offset = interleaved ? pair * 2 : (pair - pair_in_head) * 2 + pair_in_head;
    const auto other = offset + (interleaved ? 1 : head_width / 2);
    const float position = static_cast<float>(
        static_cast<std::size_t>(pos_offset) + offset / width);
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

void RoPECUDA(const Tensor& x, int head_width, float base, bool inverse,
              int pos_offset, bool interleaved, Tensor& output) {
    const std::size_t pairs = x.numel() / 2;
    if (x.dtype() == Dtype::kBFloat16) {
        RoPEKernel<<<Blocks(pairs), kThreads>>>(
            static_cast<const __nv_bfloat16*>(x.data_ptr()), x.size(1), head_width, base, inverse,
            pos_offset, interleaved, pairs, static_cast<__nv_bfloat16*>(output.data_ptr()));
    } else {
        RoPEKernel<<<Blocks(pairs), kThreads>>>(
            static_cast<const float*>(x.data_ptr()), x.size(1), head_width, base, inverse,
            pos_offset, interleaved, pairs, static_cast<float*>(output.data_ptr()));
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
