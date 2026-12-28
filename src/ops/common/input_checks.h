#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/tensor/tensor.h"
#include "core/tensor/check.h"

namespace mtensor {

// 推理复用的输出不能参与建图或覆盖仍在读取的输入。调用方完成全部校验后再递增版本。
inline void CheckInferenceStorage(const Tensor& out, std::initializer_list<const Tensor*> inputs, const char* message) {
    if (EnableGrad() || out.requires_grad() || out.grad_node() || out.empty() || !out.is_contiguous()) {
        throw std::invalid_argument(message);
    }
    for (const auto* input : inputs) {
        if (out.shares_storage(*input)) throw std::invalid_argument(message);
    }
}

inline void CheckInferenceOutput(const Tensor& out, ShapeView shape, Dtype dtype, Device device,
                                 std::initializer_list<const Tensor*> inputs, const char* message) {
    CheckInferenceStorage(out, inputs, message);
    if (out.shape() != shape || out.dtype() != dtype || out.device() != device) {
        throw std::invalid_argument(message);
    }
}

inline void CheckFloatMatrix(const Tensor& x, const char* message,
                             std::initializer_list<Dtype> dtypes = {Dtype::kFloat32}) {
    if (x.empty() || x.dim() != 2 || std::find(dtypes.begin(), dtypes.end(), x.dtype()) == dtypes.end()) {
        throw std::invalid_argument(message);
    }
}

inline Tensor Packed(const Tensor& x) {
    NogradNode guard;
    return x.contiguous();
}

inline Tensor CheckAndPackIndices(const Tensor& indices, const Tensor& data, int upper_bound) {
    if (indices.empty() || indices.dim() != 1 || indices.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("token ids must be a nonempty Int32 vector");
    }
    CheckSameDevice(indices, data, "token ids must be on the same device as the data");
    const Tensor packed = Packed(indices);
    const Tensor minimum = packed.min();
    const Tensor maximum = packed.max();
    const Tensor host_min = minimum.to(Device::kCPU);
    const Tensor host_max = maximum.to(Device::kCPU);
    if (*static_cast<const std::int32_t*>(host_min.data_ptr()) < 0 ||
        *static_cast<const std::int32_t*>(host_max.data_ptr()) >= upper_bound) {
        throw std::out_of_range("token id is outside the vocabulary");
    }
    return packed;
}

}  // namespace mtensor
