#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/matmul.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "mini_infer/core/autograd/autograd.h"
#include "core/runtime/memory.h"
#include "core/tensor/check.h"
#include "core/tensor/tensor_impl.h"
#include "ops/common/input_checks.h"
#include "ops/matmul/linear_weight.h"
#include "ops/matmul/kernels.h"

namespace mtensor {

class MatmulNode : public AutogradNode {
public:
    SavedTensor saved_inputs[2];
    std::vector<Tensor> backward(const Tensor& output_grad) override;
};

Tensor MatmulInput(const Tensor& a, Dtype weight_dtype) {
    if (a.dtype() == weight_dtype) return a;
    // 两种半精度之间经 FP32 转换；一端已经是 FP32 时，同类型 to 不分配。
    NoGradGuard no_grad;
    return a.to(Dtype::kFloat32).to(weight_dtype);
}

Tensor& matmul_out(const Tensor& a, const Tensor& b, Tensor& output) {
    profile::Scope trace(profile::Tag::Matmul);
    CheckNotEmpty(a, "matmul_out: left input must not be empty");
    CheckNotEmpty(b, "matmul_out: right input must not be empty");
    CheckNotEmpty(output, "matmul_out: output must not be empty");
    CheckSameDevice(a, b, "matmul_out: inputs must be on the same device");
    CheckSameDevice(a, output, "matmul_out: output device must match");
    if (a.dtype() != b.dtype() || a.dtype() != output.dtype()) {
        constexpr auto message = "matmul_out: mixed dtypes require floating inputs and output";
        CheckFloatingDtype(a.dtype(), message);
        CheckFloatingDtype(b.dtype(), message);
        CheckFloatingDtype(output.dtype(), message);
    }
    if (a.dim() != 2 || b.dim() != 2 || output.dim() != 2 ||
        a.size(1) != b.size(0) ||
        output.size(0) != a.size(0) || output.size(1) != b.size(1)) {
        throw std::invalid_argument("matmul_out: dimensions do not match");
    }
    if (!output.is_contiguous() || output.shares_storage(a) || output.shares_storage(b)) {
        throw std::invalid_argument("matmul_out: output must be contiguous and independent");
    }
    output.update_version();
    GetKernelTable().matmul.call(a.device(), "matmul_out", a, b, output);
    return output;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    CheckNotEmpty(a, "matmul: left input must not be empty");
    CheckNotEmpty(b, "matmul: right input must not be empty");
    CheckSameDtype(a, b, "matmul: inputs must have the same dtype");
    CheckSameDevice(a, b, "matmul: inputs must be on the same device");
    if (a.dim() != 2 || b.dim() != 2) {
        throw std::invalid_argument("matmul: inputs must be two-dimensional");
    }
    if (a.size(1) != b.size(0)) {
        throw std::invalid_argument("matmul: inner dimensions must match");
    }

    const int m = a.size(0);
    const int n = b.size(1);
    Tensor output({m, n}, a.dtype(), a.device());
    matmul_out(a, b, output);

    if (ShouldRecordGrad({&a, &b}, output.dtype())) {
        auto node = std::make_shared<MatmulNode>();
        node->record_inputs({a, b});
        node->saved_inputs[0] = SavedTensor(a);
        node->saved_inputs[1] = SavedTensor(b);
        output.set_grad_node(std::move(node));
    }
    return output;
}

Tensor Tensor::matmul(const Tensor& other) const {
    return mtensor::matmul(*this, other);
}

std::vector<Tensor> MatmulNode::backward(const Tensor& output_grad) {
    const Tensor a = saved_inputs[0].unpack("MatmulNode::backward: left input");
    const Tensor b = saved_inputs[1].unpack("MatmulNode::backward: right input");
    Tensor da(a.shape(), a.dtype(), a.device());
    Tensor db(b.shape(), b.dtype(), b.device());
    GetKernelTable().matmul_backward.call(
        a.device(), "matmul backward", a, b, output_grad, da, db);
    return {da, db};
}

bool IsPackableLinearLayout(const Tensor& weight) {
    if (weight.device() != Device::kCPU || weight.dtype() != Dtype::kBFloat16 || !weight.is_contiguous()) return false;
    if (weight.dim() == 2) return weight.size(0) % kPackedColumns == 0;
    // 已打包的参数可以重新打包，展开后的两个维度仍须能用 int 表示。
    return weight.dim() == 4 && weight.size(2) == kPackedColumns &&
           (weight.size(3) == 1 || weight.size(3) == 2) &&
           weight.size(0) <= std::numeric_limits<int>::max() / kPackedColumns &&
           weight.size(1) <= std::numeric_limits<int>::max() / weight.size(3);
}

std::array<int, 2> LinearWeightShape(const Tensor& weight) {
    if (weight.dim() == 2) return {weight.size(0), weight.size(1)};
    if (!IsPackableLinearLayout(weight)) throw std::invalid_argument("linear: invalid weight layout");
    return {weight.size(0) * kPackedColumns, weight.size(1) * weight.size(3)};
}

namespace {

// 重载会覆盖全部字节，只需准备二维写入目标。仍有旧视图时不能改变它们的存储布局。
Tensor LinearWeightDestination(const Tensor& weight) {
    const auto [n, k] = LinearWeightShape(weight);
    if (TensorImpl::HasStorageViews(weight)) return Tensor({n, k}, weight.dtype());
    return weight.dim() == 2 ? weight : weight.reshape({n, k});
}

} // namespace

bool TryPackLinearWeight(const void* source, Tensor& weight) {
    if (!source || !IsPackableLinearLayout(weight) || weight.has_grad() || weight.grad_node()) return false;
    const auto src = reinterpret_cast<std::uintptr_t>(source);
    const auto dst = reinterpret_cast<std::uintptr_t>(weight.data_ptr());
    if ((src < dst ? dst - src : src - dst) < weight.nbytes()) return false;

    NoGradGuard no_grad;
    auto packed = LinearWeightDestination(weight);
    if (!GetKernelTable().try_pack_linear_weight.call(weight.device(), "TryPackLinearWeight", source, packed)) return false;
    TensorImpl::ReplaceData(weight, std::move(packed));
    return true;
}

void ReloadPlainLinearWeight(const void* source, Tensor& weight) {
    auto restored = LinearWeightDestination(weight);
    restored.requires_grad_(true);
    CopyBytes(restored.data_ptr(), restored.device(), source, Device::kCPU, restored.nbytes());
    TensorImpl::ReplaceData(weight, std::move(restored));
}

Tensor UnpackLinearWeight(const Tensor& weight) {
    if (weight.dim() == 2) return weight;
    const auto [n, k] = LinearWeightShape(weight);
    NoGradGuard no_grad;
    // [N/16, K/group, 16, group] -> [N/16, 16, K/group, group] -> [N, K]。
    // 即使 K/group 为 1、转置后仍连续，临时矩阵也要有独立的版本计数。
    return weight.transpose(1, 2).clone().reshape({n, k});
}

void ConvertLinearWeight(Tensor& weight, Device device, Dtype dtype) {
    if (weight.dim() == 2) {
        weight.to_(device, dtype);
        return;
    }
    if (weight.device() == device && weight.dtype() == dtype) return;
    auto restored = UnpackLinearWeight(weight);
    restored.to_(device, dtype);
    TensorImpl::ReplaceData(weight, std::move(restored));
}

namespace {

int CheckPackedLinearInput(const Tensor& x, const Tensor& weight) {
    const auto [n, k] = LinearWeightShape(weight);
    CheckFloatMatrix(x, "linear: packed weights require a BF16 matrix", {Dtype::kBFloat16});
    if (x.device() != weight.device() || x.size(1) != k) {
        throw std::invalid_argument("linear: input device or width differs from weight");
    }
    if (EnableGrad()) throw std::invalid_argument("linear: packed weights require NoGradGuard");
    return n;
}

void PackedLinear(const Tensor& x, const Tensor& weight, Tensor& out) {
    profile::Scope trace(profile::Tag::Matmul);
    const auto input = x.contiguous();
    out.update_version();
    GetKernelTable().packed_matmul.call(x.device(), "linear", input, weight, out);
}

} // namespace

Tensor linear(const Tensor& x, const Tensor& weight) {
    if (weight.dim() == 2) return matmul(x, weight.transpose(0, 1));
    const int width = CheckPackedLinearInput(x, weight);
    Tensor out({x.size(0), width}, x.dtype(), x.device());
    PackedLinear(x, weight, out);
    return out;
}

Tensor& linear_out(const Tensor& x, const Tensor& weight, Tensor& out) {
    if (weight.dim() == 2) {
        if (EnableGrad() || out.requires_grad() || out.grad_node()) {
            throw std::invalid_argument("linear_out requires NoGradGuard and a detached output");
        }
        return matmul_out(x, weight.transpose(0, 1), out);
    }
    const int width = CheckPackedLinearInput(x, weight);
    const int shape[] = {x.size(0), width};
    CheckInferenceOutput(out, {shape, 2}, x.dtype(), x.device(), {&x, &weight}, "linear_out: invalid output");
    PackedLinear(x, weight, out);
    return out;
}

}  // namespace mtensor
