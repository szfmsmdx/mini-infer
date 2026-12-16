#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "ops/reduction/kernels.h"
#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/cpu/cpu_iteration.h"
#include "backend/cpu/half_math.h"

namespace mtensor {
namespace {

// 将连续的逻辑下标转换成实际存储中的元素偏移。
std::size_t ElementOffset(std::size_t index, ShapeView shape,
                          StrideView stride) {
    std::size_t offset = 0;
    for (std::size_t i = shape.size(); i > 0; --i) {
        const std::size_t dimension = static_cast<std::size_t>(shape[i - 1]);
        offset += (index % dimension) * stride[i - 1];
        index /= dimension;
    }
    return offset;
}

float ReadFloat(const void* input, Dtype dtype, std::size_t offset) {
    switch (dtype) {
        case Dtype::kFloat32: return static_cast<const float*>(input)[offset];
        case Dtype::kFloat16:
            return cpu::DecodeHalf(static_cast<const std::uint16_t*>(input) + offset);
        case Dtype::kBFloat16: return DecodeBFloat16(static_cast<const std::uint16_t*>(input) + offset);
        default: throw std::invalid_argument("extrema: unsupported floating dtype");
    }
}

std::int64_t ReadSigned(const void* input, Dtype dtype, std::size_t offset) {
    switch (dtype) {
        case Dtype::kInt8: return static_cast<const std::int8_t*>(input)[offset];
        case Dtype::kUInt8: return static_cast<const std::uint8_t*>(input)[offset];
        case Dtype::kInt16: return static_cast<const std::int16_t*>(input)[offset];
        case Dtype::kInt32: return static_cast<const std::int32_t*>(input)[offset];
        case Dtype::kInt64: return static_cast<const std::int64_t*>(input)[offset];
        default: throw std::invalid_argument("extrema: unsupported integer dtype");
    }
}

template <typename T>
T ReadExtrema(const void* input, Dtype dtype, std::size_t offset) {
    if constexpr (std::is_same_v<T, float>) return ReadFloat(input, dtype, offset);
    else return ReadSigned(input, dtype, offset);
}

// 将归约组的下标映射到输入的逻辑下标；组内以 inner_size 为步长。
std::size_t GroupStart(std::size_t group, std::size_t count, std::size_t inner_size) {
    return group / inner_size * count * inner_size + group % inner_size;
}

template <typename T>
void ExtremaTypedCPU(const Tensor& input, Tensor& output, std::size_t inner_size, bool maximum) {
    const auto* bytes = static_cast<const std::byte*>(input.data_ptr());
    auto* result = static_cast<std::byte*>(output.data_ptr());
    const std::size_t element_size = input.element_size();
    const std::size_t groups = output.numel();
    const std::size_t count = input.numel() / groups;
    const bool contiguous = input.is_contiguous();
    const auto offset_for = [&](std::size_t i) {
        return contiguous ? i : ElementOffset(i, input.shape(), input.stride());
    };
    for (std::size_t group = 0; group < groups; ++group) {
        const std::size_t start = GroupStart(group, count, inner_size);
        std::size_t best_offset = offset_for(start);
        T best = ReadExtrema<T>(bytes, input.dtype(), best_offset);
        for (std::size_t j = 1; j < count; ++j) {
            if constexpr (std::is_same_v<T, float>) {
                if (std::isnan(best)) break;
            }
            const std::size_t offset = offset_for(start + j * inner_size);
            const T candidate = ReadExtrema<T>(bytes, input.dtype(), offset);
            bool better = maximum ? candidate > best : candidate < best;
            if constexpr (std::is_same_v<T, float>) better = better || std::isnan(candidate);
            if (better) {
                best = candidate;
                best_offset = offset;
            }
        }
        std::memcpy(result + group * element_size, bytes + best_offset * element_size, element_size);
    }
}

void WriteFloat(void* output, Dtype dtype, std::size_t offset, float value) {
    if (dtype == Dtype::kFloat32) {
        static_cast<float*>(output)[offset] = value;
    } else {
        const auto bits = dtype == Dtype::kFloat16 ? cpu::EncodeHalf(value) : EncodeBFloat16(value);
        std::memcpy(static_cast<std::byte*>(output) + offset * sizeof(bits), &bits, sizeof(bits));
    }
}

// sum 和 mean 共用这套分组逻辑。每组读取 count 个元素，根据 mean 写回总和或均值。
// 后端用 dim == -1 表示全量归约。指定维度时，固定其他维度的坐标，沿 dim 的 stride 读取一组。
// 例如形状为 [2, 3]、dim 为 1 时，按行分成 2 组，每组 3 个元素。
// 整数求和用无符号加法实现 Int64 回绕。浮点用 FP32 累加，求均值时在写回原类型前完成除法。
void ReduceSum(const void* input, void* output, Dtype dtype, ShapeView shape,
               StrideView stride, std::size_t numel, int dim, bool mean) {
    const std::size_t count = dim == -1 ? numel : shape[dim];
    const std::size_t groups = numel / count;
    // 两个 BF16 大数相加可能溢出 FP32。仅在求两项均值时改算 a / 2 + b / 2，累加后无需再除。
    const bool average_pair = mean && count == 2 && dtype == Dtype::kBFloat16;
    DispatchAllDtypes(dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        using Acc = std::conditional_t<std::is_integral_v<T>, std::uint64_t, float>;
        const auto* data = static_cast<const T*>(input);
        for (std::size_t i = 0; i < groups; ++i) {
            Acc total = 0;
            const auto add = [&](std::size_t offset) {
                if constexpr (std::is_integral_v<T>)
                    total += static_cast<Acc>(data[offset]);
                else {
                    const float value = cpu::Load(data[offset]);
                    total += average_pair ? value * 0.5f : value;
                }
            };
            if (dim == -1) {
                ForEachOffset(shape, stride, add);
            } else {
                // 跳过归约维，计算这一组在输入视图内的起点。
                std::size_t index = i;
                std::size_t base = 0;
                for (int axis = static_cast<int>(shape.size()) - 1; axis >= 0; --axis) {
                    if (axis == dim) continue;
                    base += (index % shape[axis]) * stride[axis];
                    index /= shape[axis];
                }
                for (std::size_t j = 0; j < count; ++j) add(base + j * stride[dim]);
            }
            if constexpr (std::is_integral_v<T>) {
                std::memcpy(static_cast<std::byte*>(output) + i * sizeof(total), &total, sizeof(total));
            } else {
                if (mean && !average_pair) total /= static_cast<float>(count);
                static_cast<T*>(output)[i] = cpu::Store<T>(total);
            }
        }
    });
}

}  // namespace

// 对整个输入求和，输出一个标量。
void SumCPU(const void* input, void* output, Dtype dtype, ShapeView shape,
            StrideView stride, std::size_t numel) {
    ReduceSum(input, output, dtype, shape, stride, numel, -1, false);
}

// 沿 dim 分组求和，按输出的逻辑顺序依次写入各组的和。
void SumCPU(const void* input, void* output, Dtype dtype, ShapeView shape,
            StrideView stride, std::size_t numel, int dim) {
    ReduceSum(input, output, dtype, shape, stride, numel, dim, false);
}

// 算子入口已根据 keepdim 确定 out 的形状。直接写入各组均值，避免用半精度 Tensor 暂存可能溢出的和。
void MeanCPU(const Tensor& input, int dim, bool /*keepdim*/, Tensor& out) {
    ReduceSum(input.data_ptr(), out.data_ptr(), input.dtype(), input.shape(), input.stride(), input.numel(), dim, true);
}

// 每组的输入元素共享同一个梯度，即该组的上游梯度除以组内元素数。
// 先按上游梯度的形状计算每组的梯度，再按需补回归约维，广播到输入形状。
void MeanBackwardCPU(const Tensor& input, const Tensor& output_grad, int dim, Tensor& dx) {
    const float count = static_cast<float>(dim == -1 ? input.numel() : input.size(dim));
    Tensor scaled_grad(output_grad.shape(), input.dtype(), input.device());
    DispatchFloatingDtypes(input.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* grad = static_cast<const T*>(output_grad.data_ptr());
        auto* scaled = static_cast<T*>(scaled_grad.data_ptr());
        if constexpr (std::is_same_v<T, Float16>) {
            const float scale = 1.0f / count;
            // 若 FP16 能精确表示 scale，就乘以倒数。否则用 FP32 直接除以 count，避免倒数提前舍入。
            if (cpu::Load(cpu::Store<T>(scale)) == scale) {
                ForEachOffset(output_grad.shape(), output_grad.stride(), [&](std::size_t offset) {
                    *scaled++ = cpu::ScaleHalf(scale, grad[offset]);
                });
                return;
            }
        }
        ForEachOffset(output_grad.shape(), output_grad.stride(), [&](std::size_t offset) {
            *scaled++ = cpu::Store<T>(cpu::Load(grad[offset]) / count);
        });
    });
    if (dim >= 0 && scaled_grad.dim() != input.dim()) {
        scaled_grad = scaled_grad.unsqueeze(dim);
    }
    dx = scaled_grad.broadcast(input.shape());
}

void ExtremaCPU(const Tensor& input, Tensor& output, std::size_t inner_size, bool maximum) {
    const Dtype dtype = input.dtype();
    if (dtype == Dtype::kFloat32 || dtype == Dtype::kFloat16 || dtype == Dtype::kBFloat16) {
        ExtremaTypedCPU<float>(input, output, inner_size, maximum);
    } else {
        ExtremaTypedCPU<std::int64_t>(input, output, inner_size, maximum);
    }
}

void ExtremaGradCPU(const Tensor& input, const Tensor& extrema, const Tensor& grad,
                    Tensor& input_grad, std::size_t inner_size) {
    const Dtype dtype = input.dtype();
    const auto* data = input.data_ptr();
    auto* output = input_grad.data_ptr();
    const std::size_t groups = extrema.numel();
    const std::size_t count = input.numel() / groups;
    const bool contiguous = input.is_contiguous();
    for (std::size_t group = 0; group < groups; ++group) {
        const std::size_t start = GroupStart(group, count, inner_size);
        const float best = ReadFloat(extrema.data_ptr(), dtype, group);
        const auto matches = [&](std::size_t i) {
            const auto offset = contiguous ? i : ElementOffset(i, input.shape(), input.stride());
            const float value = ReadFloat(data, dtype, offset);
            return value == best || (std::isnan(value) && std::isnan(best));
        };
        std::size_t ties = 0;
        for (std::size_t j = 0; j < count; ++j) {
            ties += matches(start + j * inner_size);
        }
        const float share = ReadFloat(grad.data_ptr(), dtype, group) / static_cast<float>(ties);
        for (std::size_t j = 0; j < count; ++j) {
            const std::size_t i = start + j * inner_size;
            WriteFloat(output, dtype, i, matches(i) ? share : 0.0f);
        }
    }
}

}  // namespace mtensor
