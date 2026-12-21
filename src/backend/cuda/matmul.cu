#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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
constexpr int kProjectionWarps = 4;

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

// A[M,K] @ weight[N,K].T。一个 warp 沿 K 连续读取 64 个 BF16，用 FP32 累加。
// 单 token 只算一行；小批量在寄存器里跨行复用权重、跨列复用输入。
template <int Rows, int Cols>
__global__ void MatmulBF16SmallM(const __nv_bfloat162* a, const __nv_bfloat162* weight,
                                __nv_bfloat16* output, int m, int pairs, int n,
                                std::size_t a_step, std::size_t weight_step) {
    const int col = (blockIdx.x * blockDim.y + threadIdx.y) * Cols;
    if (col >= n) return;
    float sums[Rows][Cols] = {};
    // 尾块用最后一个有效行或列补齐，只写回实际尺寸内的结果。
#pragma unroll 3
    for (int p = threadIdx.x; p < pairs; p += kWarpSize) {
        float2 w[Cols];
#pragma unroll
        for (int j = 0; j < Cols; ++j) {
            w[j] = __bfloat1622float2(weight[min(col + j, n - 1) * weight_step + p]);
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float2 x = __bfloat1622float2(a[min(i, m - 1) * a_step + p]);
#pragma unroll
            for (int j = 0; j < Cols; ++j) {
                sums[i][j] += x.x * w[j].x;
                sums[i][j] += x.y * w[j].y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
        for (int j = 0; j < Cols; ++j) {
            float sum = sums[i][j];
            for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            }
            if (threadIdx.x == 0 && i < m && col + j < n) {
                StoreHalf(output[static_cast<std::size_t>(i) * n + col + j], sum);
            }
        }
    }
}

// 连续 BF16 投影：一个 block 处理 Rows 个 token 和 16 个输出列，4 个 warp 分摊 K。
// 按 W[16,K] @ X[8,K].T 的顺序用 Tensor Core 算 16×8，再按 [token, 列] 写回。
template <int Rows>
__global__ void MatmulBF16Projection(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* output,
                                     int m, int k, int n) {
    const int row0 = blockIdx.y * Rows;
    const int col0 = blockIdx.x * kTile;
#if __CUDA_ARCH__ >= 800
    constexpr int groups = Rows / 8;
    constexpr int warps = kProjectionWarps;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int group = lane / 4, pair = lane % 4;
    // 四个相邻线程从同一行各取 8 个 BF16。两个操作数用相同的 K 排列，分两次 MMA 消费。
    // 64 行块同时寻址 8 组输入。入口检查了 X 的向量数，权重基址仍用 size_t。
    using Offset = std::conditional_t<Rows == 64, int, std::size_t>;
    const Offset stride = k / 8;
    const auto* weights = reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(col0 + group) * stride + pair;
    const auto* inputs = reinterpret_cast<const uint4*>(x) + pair;
    float sums[groups][4] = {};
    // 较大的行块需要更多累加器，限制循环展开以控制寄存器占用。
    constexpr int unroll_factor = Rows <= 32 ? 3 : 1;
#pragma unroll unroll_factor
    for (int p = warp * 4; p < k / 8; p += warps * 4) {
        // 先发出各组独立的读请求，再按原顺序累加。
        uint4 activations[groups];
#pragma unroll
        for (int j = 0; j < groups; ++j) {
            const int row = min(row0 + j * 8 + group, m - 1);
            activations[j] = inputs[row * stride + p];
        }
        const uint4 lo = weights[p];
        const uint4 hi = weights[8 * stride + p];
#pragma unroll
        for (int j = 0; j < groups; ++j) {
            const uint4 v = activations[j];
            auto& s = sums[j];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                : "r"(lo.x), "r"(hi.x), "r"(lo.y), "r"(hi.y), "r"(v.x), "r"(v.y));
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                : "r"(lo.z), "r"(hi.z), "r"(lo.w), "r"(hi.w), "r"(v.z), "r"(v.w));
        }
    }
    // warp 0 合并各 warp 的 FP32 部分和。每个 lane 负责相邻两行，列号相差 8。
    __shared__ float partial[warps - 1][groups][4][kWarpSize];
    if (warp != 0) {
#pragma unroll
        for (int j = 0; j < groups; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[warp - 1][j][i][lane] = sums[j][i];
        }
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < groups; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float value = sums[j][i];
#pragma unroll
            for (int t = 0; t < warps - 1; ++t) value += partial[t][j][i][lane];
            const int row = row0 + j * 8 + pair * 2 + i % 2;
            const int col = col0 + group + i / 2 * 8;
            if (row < m) StoreHalf(output[static_cast<std::size_t>(row) * n + col], value);
        }
    }
#else
    // SM80 以下没有 BF16 MMA 指令。
    const int col = col0 + threadIdx.x % kTile;
    for (int row = row0 + threadIdx.y * 2 + threadIdx.x / kTile; row < m && row < row0 + Rows; row += 2 * kProjectionWarps) {
        float sum = 0.0f;
        for (int p = 0; p < k; ++p) {
            sum += static_cast<float>(x[static_cast<std::size_t>(row) * k + p]) *
                   static_cast<float>(w[static_cast<std::size_t>(col) * k + p]);
        }
        StoreHalf(output[static_cast<std::size_t>(row) * n + col], sum);
    }
#endif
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
            // Tensor Core 路径的两个输入均沿 K 连续，行首可按 uint4 读取。
            if (dtype == Dtype::kBFloat16 && m > 1 && m <= 64 * 65535 && k >= 64 && k % 32 == 0 && n % kTile == 0 &&
                (m <= 32 || static_cast<std::size_t>(m) * (k / 8) <= std::numeric_limits<int>::max()) &&
                lhs_stride.col == 1 && rhs_stride.row == 1 && lhs_stride.row == static_cast<std::size_t>(k) &&
                rhs_stride.col == static_cast<std::size_t>(k) &&
                reinterpret_cast<std::uintptr_t>(a) % alignof(uint4) == 0 &&
                reinterpret_cast<std::uintptr_t>(b) % alignof(uint4) == 0) {
                const dim3 block(kWarpSize, kProjectionWarps);
                const dim3 grid(n / kTile, (m - 1) / 64 + 1);
                auto* x = static_cast<const __nv_bfloat16*>(a);
                auto* weight = static_cast<const __nv_bfloat16*>(b);
                auto* out = static_cast<__nv_bfloat16*>(output);
                if (m <= 8) MatmulBF16Projection<8><<<grid, block>>>(x, weight, out, m, k, n);
                else if (m <= 16) MatmulBF16Projection<16><<<grid, block>>>(x, weight, out, m, k, n);
                else if (m <= 32) MatmulBF16Projection<32><<<grid, block>>>(x, weight, out, m, k, n);
                else MatmulBF16Projection<64><<<grid, block>>>(x, weight, out, m, k, n);
                break;
            }
            // 视图的首地址和各行起点都要满足 BF16 对齐读取；其余布局沿用通用路径。
            if (dtype == Dtype::kBFloat16 && m <= 8 && k >= 2 * kWarpSize && k % 2 == 0 &&
                lhs_stride.col == 1 && rhs_stride.row == 1 && lhs_stride.row % 2 == 0 && rhs_stride.col % 2 == 0 &&
                reinterpret_cast<std::uintptr_t>(a) % alignof(__nv_bfloat162) == 0 &&
                reinterpret_cast<std::uintptr_t>(b) % alignof(__nv_bfloat162) == 0) {
                constexpr int warps = 4;
                const dim3 block(kWarpSize, warps);
                constexpr int cols = 4;
                const int blocks = (n - 1) / (warps * cols) + 1;
                const auto* x = static_cast<const __nv_bfloat162*>(a);
                const auto* weight = static_cast<const __nv_bfloat162*>(b);
                auto* out = static_cast<__nv_bfloat16*>(output);
                const auto a_step = lhs_stride.row / 2, weight_step = rhs_stride.col / 2;
                if (m == 1) {
                    MatmulBF16SmallM<1, 1><<<(n - 1) / warps + 1, block>>>(x, weight, out, m, k / 2, n, a_step, weight_step);
                } else if (m <= 4) {
                    MatmulBF16SmallM<4, cols><<<blocks, block>>>(x, weight, out, m, k / 2, n, a_step, weight_step);
                } else {
                    MatmulBF16SmallM<8, cols><<<blocks, block>>>(x, weight, out, m, k / 2, n, a_step, weight_step);
                }
                break;
            }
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
