#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>

#include "ops/copy/copy.h"
#include "mini_infer/core/tensor/tensor.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "core/tensor/check.h"
#include "mini_infer/core/autograd/autograd.h"
#include "ops/copy/nodes.h"
#include "core/runtime/memory.h"
#include "core/tensor/tensor_impl.h"

namespace mtensor {
namespace {

void CheckCastDtypes(Dtype src, Dtype dst, const char* message) {
    const bool to_float32 = dst == Dtype::kFloat32 && dtype_size(src) != 0;
    const bool from_float32 = src == Dtype::kFloat32 && CheckGradDtype(dst);
    if (!to_float32 && !from_float32) throw std::invalid_argument(message);
}

}  // namespace

Tensor& Tensor::copy_(const Tensor& src) {
    /*
    使用示例（a、b 是形状和类型相同的 CPU Tensor）:
        b.copy_(a);
    现有 copy_ 接口不支持数据重叠情况:
        原数据：     [0, 1, 2, 3]
        src：        [0, 1, 2]
        dst：           [1, 2, 3]
    */

    CheckSameShape(*this, src, "Tensor::copy_: shapes must match");
    CheckSameDevice(*this, src, "Tensor::copy_: devices must match");
    CheckSameDtype(*this, src, "Tensor::copy_: dtypes must match");

    if (empty() != src.empty()) {
        throw std::invalid_argument("Tensor::copy_: empty states must match");
    }
    if (empty()) {  // empty = empty 的情况直接跳过
        return *this;
    }
    CheckBroadcastWritable(*this);

    if (data_ptr() == src.data_ptr() && stride() == src.stride()) {
        return *this;
    }

    if (impl_->storage == src.impl_->storage) {
        if (!is_contiguous() || !src.is_contiguous()) {
            throw std::invalid_argument("Tensor::copy_: shared non-contiguous storage is not supported");
        }
        const auto dst_offset = impl_->storage_offset;
        const auto src_offset = src.impl_->storage_offset;
        const auto distance = dst_offset > src_offset ? dst_offset - src_offset : src_offset - dst_offset;
        if (distance < numel()) {
            throw std::invalid_argument("Tensor::copy_: overlapping storage is not supported");
        }
    }

    if (is_contiguous() && src.is_contiguous()) {
        update_version();
        CopyBytes(data_ptr(), device(), src.data_ptr(), src.device(), nbytes());
    } else {
        update_version();
        GetKernelTable().copy_strided.call(device(), "Tensor::copy_", src, *this);
    }
    return *this;
}

Tensor& cast_out(const Tensor& src, Tensor& dst) {
    if (src.dtype() == dst.dtype()) return dst.copy_(src);
    profile::Scope trace(profile::Tag::Cast);
    CheckCastDtypes(src.dtype(), dst.dtype(), "cast_out: unsupported dtype conversion");
    CheckNotEmpty(src, "cast_out: empty source");
    CheckNotEmpty(dst, "cast_out: empty destination");
    CheckSameShape(src, dst, "cast_out: shapes must match");
    CheckSameDevice(src, dst, "cast_out: devices must match");
    if (!dst.is_contiguous() || dst.shares_storage(src)) {
        throw std::invalid_argument("cast_out: output must be contiguous and independent");
    }
    dst.update_version();
    GetKernelTable().cast.call(src.device(), "cast_out", src, dst);
    return dst;
}

Tensor Tensor::to(Device device) const {
    if (device == this->device()) {
        return *this;
    }
    if (device != Device::kCPU && device != Device::kCUDA) {
        throw std::invalid_argument("Tensor::to: unsupported device");
    }
    (void)GetDeviceContext(device);

    if (!is_contiguous()) {
        return clone().to(device);
    }

    if (empty()) return EmptyWithOptions(dtype(), device);

    Tensor result(shape(), dtype(), device);
    CopyBytes(result.data_ptr(), device, data_ptr(), this->device(), nbytes());
    if (ShouldRecordGrad({this}, result.dtype())) {
        auto node = std::make_shared<ToDeviceNode>();
        node->record_inputs({*this});
        node->input_device = this->device();
        result.set_grad_node(node);
    }
    return result;
}

Tensor Tensor::to(Dtype dtype) const {
    if (dtype == this->dtype()) return *this;
    profile::Scope trace(profile::Tag::Cast);
    CheckCastDtypes(this->dtype(), dtype, "Tensor::to: unsupported dtype conversion");
    if (empty()) return EmptyWithOptions(dtype, device());

    Tensor result(shape(), dtype, device());
    GetKernelTable().cast.call(device(), "Tensor::to(dtype)", *this, result);

    if (CheckGradDtype(this->dtype()) && ShouldRecordGrad({this}, result.dtype())) {
        auto node = std::make_shared<ToDtypeNode>();
        node->record_inputs({*this});
        result.set_grad_node(node);
    }
    return result;
}

Tensor& Tensor::to_(Device device) {
    return to_(device, dtype());
}

Tensor& Tensor::to_(Dtype dtype) {
    return to_(device(), dtype);
}

Tensor& Tensor::to_(Device device, Dtype dtype) {
    if (device == this->device() && dtype == this->dtype()) return *this;
    if (grad_node()) throw std::invalid_argument("Tensor::to_ requires a leaf tensor");

    NoGradGuard no_grad;
    auto converted = to(device);
    // 现有 cast 内核通过 FP32 在两种半精度之间转换。
    if ((this->dtype() == Dtype::kFloat16 && dtype == Dtype::kBFloat16) ||
        (this->dtype() == Dtype::kBFloat16 && dtype == Dtype::kFloat16)) {
        converted = converted.to(Dtype::kFloat32);
    }
    if (converted.dtype() != dtype) converted = converted.to(dtype);
    if (!impl_) {
        // 移动后的空句柄没有共享的 TensorImpl。
        *this = std::move(converted);
        return *this;
    }
    if (has_grad()) grad().to_(device, dtype);

    // 保留共享句柄的身份。旧视图的前向快照失效，新存储从此独立计数。
    update_version();
    *converted.impl_->version = version();
    converted.impl_->autograd_meta = std::move(impl_->autograd_meta);
    *impl_ = std::move(*converted.impl_);
    return *this;
}

Tensor Tensor::clone() const {
    /*
    使用示例:
        Tensor b = a.clone();
    */

    Tensor result = empty() ? EmptyWithOptions(dtype(), device()) : Tensor(shape(), dtype(), device());
    if (!empty()) {
        if (is_contiguous()) {
            CopyBytes(result.data_ptr(), device(), data_ptr(), device(), nbytes());
        } else {
            GetKernelTable().copy_strided.call(device(), "Tensor::clone", *this, result);
        }
    }

    if (ShouldRecordGrad({this}, result.dtype())) {
        auto node = std::make_shared<CloneNode>();
        node->record_inputs({*this});
        result.set_grad_node(node);
    }

    return result;
}


std::vector<Tensor> CloneNode::backward(const Tensor& output_grad) {
    return { output_grad };
}

std::vector<Tensor> ToDeviceNode::backward(const Tensor& output_grad) {
    // auto_grad 引擎确保不会循环建图
    return {output_grad.to(input_device)};
}

std::vector<Tensor> ToDtypeNode::backward(const Tensor& output_grad) {
    return {output_grad.to(inputs[0].dtype())};
}

}  // namespace mtensor
