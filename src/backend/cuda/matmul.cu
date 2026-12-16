#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "ops/matmul/kernels.h"
#include "mini_infer/ops/matmul.h"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

struct MatrixStride {
    std::size_t row;
    std::size_t col;
};

constexpr int kThreads = 256;
constexpr int kTile = 16;
constexpr int kWarpSize = 32;

__device__ void StoreHalf(__half& output, float value) { output = __float2half_rn(value); }
__device__ void StoreHalf(__nv_bfloat16& output, float value) {
    output = __float2bfloat16_rn(value);
}

__global__ void SgemmKernel(const float* a, const float* b, float* output,
                            int k, int n, std::size_t numel,
                            MatrixStride a_stride, MatrixStride b_stride) {
    for (std::size_t index = threadIdx.x; index < numel; index += blockDim.x) {
        const std::size_t a_row = (index / n) * a_stride.row;
        const std::size_t b_col = (index % n) * b_stride.col;
        float sum = 0;
        for (int p = 0; p < k; ++p) {
            sum += a[a_row + p * a_stride.col] * b[p * b_stride.row + b_col];
        }
        output[index] = sum;
    }
}

// 每个 block 只有一个 warp，32 个线程每轮协作计算一个 16×16 输出块。
// FP16 从 SM70 起、BF16 从 SM80 起使用 WMMA 调用 Tensor Core，沿 K 维每次处理 16 项。
// 同一个输出块沿 K 维用 FP32 累加，完成所有点积后才将结果转回输入类型。
template <typename Half>
__global__ void MatmulHalfKernel(const Half* a, const Half* b, Half* output,
                                 std::size_t m, std::size_t k, std::size_t n,
                                 MatrixStride a_stride, MatrixStride b_stride) {
    // blockIdx.x 选定块列。块行数超过 gridDim.y 时，同一 warp 跨步处理后续块行。
    const std::size_t col0 = blockIdx.x * kTile;
    for (std::size_t row0 = blockIdx.y * kTile; row0 < m; row0 += gridDim.y * kTile) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (__CUDA_ARCH__ >= 800 || std::is_same_v<Half, __half>) {
            namespace wmma = nvcuda::wmma;
            __shared__ __align__(32) Half lhs[kTile * kTile];
            __shared__ __align__(32) Half rhs[kTile * kTile];
            __shared__ __align__(32) float result[kTile * kTile];
            wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, Half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, Half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, kTile, kTile, kTile, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (std::size_t p0 = 0; p0 < k; p0 += kTile) {
                // 按原视图的 stride 取数，在对齐的共享内存中按行存 A、按列存 B。
                // 连续输入和权重下，Linear 的 B = weight.T，A 和 B 都能沿 K 连续读。
                // 边界外补零，让 WMMA 始终读取完整块。
                for (int i = threadIdx.x; i < kTile * kTile; i += kWarpSize) {
                    const auto row = row0 + i / kTile;
                    const auto col = col0 + i / kTile;
                    const auto p = p0 + i % kTile;
                    lhs[i] = row < m && p < k ? a[row * a_stride.row + p * a_stride.col] : Half(0.0f);
                    rhs[i] = col < n && p < k ? b[p * b_stride.row + col * b_stride.col] : Half(0.0f);
                }
                // 等整个 warp 填好两个输入块，再加载到各线程持有的 fragment 中。
                __syncwarp();
                wmma::load_matrix_sync(a_frag, lhs, kTile);
                wmma::load_matrix_sync(b_frag, rhs, kTile);
                wmma::mma_sync(acc, a_frag, b_frag, acc);
                __syncwarp();
            }
            // 先将整个输出块按行写入共享内存，再由各线程只写回 M、N 范围内的元素。
            wmma::store_matrix_sync(result, acc, kTile, wmma::mem_row_major);
            __syncwarp();
            for (int i = threadIdx.x; i < kTile * kTile; i += kWarpSize) {
                const auto row = row0 + i / kTile;
                const auto col = col0 + i % kTile;
                if (row < m && col < n) StoreHalf(output[row * n + col], result[i]);
            }
            __syncwarp();
        } else
#endif
        {
            // 编译目标不支持对应的 WMMA 时，各线程用 FP32 乘加，独立计算分配到的输出元素。
            for (int i = threadIdx.x; i < kTile * kTile; i += kWarpSize) {
                const auto row = row0 + i / kTile;
                const auto col = col0 + i % kTile;
                if (row >= m || col >= n) continue;
                float sum = 0.0f;
                for (std::size_t p = 0; p < k; ++p) {
                    sum += static_cast<float>(a[row * a_stride.row + p * a_stride.col]) *
                           static_cast<float>(b[p * b_stride.row + col * b_stride.col]);
                }
                StoreHalf(output[row * n + col], sum);
            }
        }
    }
}

template <typename U>
__global__ void MatmulIntegerKernel(const void* a, const void* b, void* output,
                                    int k, int n, std::size_t numel,
                                    MatrixStride a_stride, MatrixStride b_stride) {
    using Acc = std::conditional_t<(sizeof(U) < sizeof(std::uint32_t)), std::uint32_t, U>;
    const auto* a_data = static_cast<const U*>(a);
    const auto* b_data = static_cast<const U*>(b);
    auto* output_data = static_cast<U*>(output);
    for (std::size_t index = threadIdx.x; index < numel; index += blockDim.x) {
        const std::size_t a_row = (index / n) * a_stride.row;
        const std::size_t b_col = (index % n) * b_stride.col;
        Acc sum = 0;
        for (int p = 0; p < k; ++p) {
            const Acc lhs = a_data[a_row + p * a_stride.col];
            const Acc rhs = b_data[p * b_stride.row + b_col];
            sum += lhs * rhs;
        }
        output_data[index] = static_cast<U>(sum);
    }
}

}  // namespace

void MatmulCUDA(const void* a, const void* b, void* output, Dtype dtype,
                int m, int k, int n, StrideView a_stride,
                StrideView b_stride) {
    if (m == 0 || n == 0) return;
    const std::size_t numel = static_cast<std::size_t>(m) * n;
    const MatrixStride lhs_stride{a_stride[0], a_stride[1]};
    const MatrixStride rhs_stride{b_stride[0], b_stride[1]};
    switch (dtype) {
        case Dtype::kFloat32:
            SgemmKernel<<<1, kThreads>>>(static_cast<const float*>(a),
                                        static_cast<const float*>(b),
                                        static_cast<float*>(output),
                                        k, n, numel, lhs_stride, rhs_stride);
            break;
        case Dtype::kFloat16:
        case Dtype::kBFloat16: {
            const dim3 grid((n - 1) / kTile + 1, std::min((m - 1) / kTile + 1, 65535));
            if (dtype == Dtype::kFloat16) {
                MatmulHalfKernel<<<grid, kWarpSize>>>(static_cast<const __half*>(a),
                                                      static_cast<const __half*>(b), static_cast<__half*>(output),
                                                      m, k, n, lhs_stride, rhs_stride);
            } else {
                MatmulHalfKernel<<<grid, kWarpSize>>>(static_cast<const __nv_bfloat16*>(a),
                                                      static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(output),
                                                      m, k, n, lhs_stride, rhs_stride);
            }
            break;
        }
        // 用无符号运算保留输出类型的回绕语义。
        case Dtype::kInt8:
        case Dtype::kUInt8:
            MatmulIntegerKernel<std::uint8_t><<<1, kThreads>>>(a, b, output, k, n, numel, lhs_stride, rhs_stride);
            break;
        case Dtype::kInt16:
            MatmulIntegerKernel<std::uint16_t><<<1, kThreads>>>(a, b, output, k, n, numel, lhs_stride, rhs_stride);
            break;
        case Dtype::kInt32:
            MatmulIntegerKernel<std::uint32_t><<<1, kThreads>>>(a, b, output, k, n, numel, lhs_stride, rhs_stride);
            break;
        case Dtype::kInt64:
            MatmulIntegerKernel<std::uint64_t><<<1, kThreads>>>(a, b, output, k, n, numel, lhs_stride, rhs_stride);
            break;
        default:
            throw std::invalid_argument("MatmulCUDA: unsupported dtype");
    }
    CUDA_CHECK(cudaGetLastError());
}

void MatmulBackwardCUDA(const Tensor& a, const Tensor& b, const Tensor& grad,
                        Tensor& da, Tensor& db) {
    matmul_out(grad, b.transpose(0, 1), da);
    matmul_out(a.transpose(0, 1), grad, db);
}

}  // namespace mtensor
