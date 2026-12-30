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
#include "core/tensor/check.h"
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

std::array<int, 2> LinearWeightShape(const Tensor& weight) {
    if (weight.dim() == 2) return {weight.size(0), weight.size(1)};
    if (weight.dim() != 4 || weight.device() != Device::kCPU || weight.dtype() != Dtype::kBFloat16 ||
        !weight.is_contiguous() || weight.size(2) != kPackedColumns ||
        (weight.size(3) != 1 && weight.size(3) != 2) ||
        weight.size(0) > std::numeric_limits<int>::max() / kPackedColumns ||
        weight.size(1) > std::numeric_limits<int>::max() / weight.size(3)) {
        throw std::invalid_argument("linear: invalid weight layout");
    }
    return {weight.size(0) * kPackedColumns, weight.size(1) * weight.size(3)};
}

bool can_pack_linear_weight(const Tensor& weight) {
    return weight.device() == Device::kCPU && weight.dtype() == Dtype::kBFloat16 &&
           weight.dim() == 2 && weight.is_contiguous() && weight.size(0) % kPackedColumns == 0;
}

bool try_pack_linear_weight(const void* source, Tensor& weight) {
    if (!source || !can_pack_linear_weight(weight)) return false;
    const auto src = reinterpret_cast<std::uintptr_t>(source);
    const auto dst = reinterpret_cast<std::uintptr_t>(weight.data_ptr());
    if ((src < dst ? dst - src : src - dst) < weight.nbytes()) return false;

    NoGradGuard no_grad;
    if (!GetKernelTable().try_pack_linear_weight.call(weight.device(), "try_pack_linear_weight", source, weight)) return false;
    weight.update_version();
    return true;
}

Tensor unpack_linear_weight(const Tensor& weight) {
    if (weight.dim() == 2) return weight;
    const auto [n, k] = LinearWeightShape(weight);
    NoGradGuard no_grad;
    // [N/16, K/group, 16, group] -> [N/16, 16, K/group, group] -> [N, K]
    return weight.transpose(1, 2).contiguous().reshape({n, k});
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
