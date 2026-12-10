#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "mini_infer/ops/embedding.h"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

unsigned int Blocks(std::size_t count) {
    return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
}

template <typename T>
__global__ void EmbeddingKernel(const T* weight, const std::int32_t* ids,
                                int width, std::size_t count, T* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const std::size_t index = static_cast<std::size_t>(ids[i / width]) * width + i % width;
        output[i] = weight[index];
    }
}

__global__ void GroupEmbeddingRows(const std::int32_t* ids, int rows, int* first, int* next) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < rows) next[i] = atomicExch(first + ids[i], static_cast<int>(i));
}

template <typename T>
__global__ void EmbeddingGradKernel(const T* grad, const std::int32_t* ids, const int* first, const int* next,
                                    int width, std::size_t count, T* weight_grad) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = static_cast<int>(i / width);
    const int id = ids[row];
    // 每个 token 只由链首行写梯度；同列所有贡献在寄存器里以 FP32 累加。
    if (first[id] != row) return;
    const auto col = i % width;
    float sum = 0;
    for (; row >= 0; row = next[row]) {
        sum += static_cast<float>(grad[static_cast<std::size_t>(row) * width + col]);
    }
    weight_grad[static_cast<std::size_t>(id) * width + col] = static_cast<T>(sum);
}

}  // namespace

void EmbeddingCUDA(const Tensor& weight, const Tensor& indices, Tensor& output) {
    const auto* ids = static_cast<const std::int32_t*>(indices.data_ptr());
    if (weight.dtype() != Dtype::kFloat32) {
        EmbeddingKernel<<<Blocks(output.numel()), kThreads>>>(
            static_cast<const std::uint16_t*>(weight.data_ptr()), ids, weight.size(1), output.numel(),
            static_cast<std::uint16_t*>(output.data_ptr()));
    } else {
        EmbeddingKernel<<<Blocks(output.numel()), kThreads>>>(
            static_cast<const float*>(weight.data_ptr()), ids, weight.size(1), output.numel(),
            static_cast<float*>(output.data_ptr()));
    }
    CUDA_CHECK(cudaGetLastError());
}

void EmbeddingGradCUDA(const Tensor& grad, const Tensor& indices, Tensor& weight_grad) {
    const auto* ids = static_cast<const std::int32_t*>(indices.data_ptr());
    Tensor first({weight_grad.size(0)}, Dtype::kInt32, grad.device());
    Tensor next(indices.shape(), Dtype::kInt32, grad.device());
    auto* first_row = static_cast<int*>(first.data_ptr());
    auto* next_row = static_cast<int*>(next.data_ptr());
    CUDA_CHECK(cudaMemsetAsync(first_row, 0xff, first.nbytes(), nullptr));
    GroupEmbeddingRows<<<Blocks(indices.numel()), kThreads>>>(ids, indices.size(0), first_row, next_row);
    CUDA_CHECK(cudaGetLastError());
    const auto launch = [&](auto* result) {
        using T = std::remove_pointer_t<decltype(result)>;
        EmbeddingGradKernel<<<Blocks(grad.numel()), kThreads>>>(static_cast<const T*>(grad.data_ptr()),
                                                                ids, first_row, next_row, weight_grad.size(1), grad.numel(), result);
    };
    if (grad.dtype() == Dtype::kFloat16)
        launch(static_cast<__half*>(weight_grad.data_ptr()));
    else if (grad.dtype() == Dtype::kBFloat16)
        launch(static_cast<__nv_bfloat16*>(weight_grad.data_ptr()));
    else
        launch(static_cast<float*>(weight_grad.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
