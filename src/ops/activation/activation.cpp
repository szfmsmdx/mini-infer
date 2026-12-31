#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/activation.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "mini_infer/core/autograd/autograd.h"
#include "core/tensor/check.h"
#include "mini_infer/ops/matmul.h"
#include "ops/common/fused_kernel_checks.h"
#include "ops/common/input_checks.h"
#include "ops/matmul/linear_weight.h"

namespace mtensor {
namespace {

class SigmoidNode : public AutogradNode {
public:
    SavedTensor saved_input;
    SavedTensor saved_output;
    std::vector<Tensor> backward(const Tensor& output_grad) override;
};

class SiluNode : public AutogradNode {
public:
    SavedTensor saved_input;
    std::vector<Tensor> backward(const Tensor& output_grad) override;
};

std::vector<Tensor> SigmoidNode::backward(const Tensor& output_grad) {
    const Tensor x = saved_input.unpack("SigmoidNode::backward");
    (void)saved_output.unpack("SigmoidNode::backward");
    Tensor dx(x.shape(), x.dtype(), x.device());
    GetKernelTable().sigmoid_backward.call(
        x.device(), "sigmoid backward", x, output_grad, dx);
    return {dx};
}

std::vector<Tensor> SiluNode::backward(const Tensor& output_grad) {
    const Tensor x = saved_input.unpack("SiluNode::backward");
    Tensor dx(x.shape(), x.dtype(), x.device());
    GetKernelTable().silu_backward.call(
        x.device(), "silu backward", x, output_grad, dx);
    return {dx};
}

int CheckGateUpSwiGLUInputs(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight) {
    CheckNotEmpty(x, "gate_up_swiglu: empty input");
    CheckFloatingDtype(x.dtype(), "gate_up_swiglu: inputs must have floating dtype");
    for (const auto* weight : {&gate_weight, &up_weight}) {
        CheckNotEmpty(*weight, "gate_up_swiglu: empty weight");
        CheckSameDevice(x, *weight, "gate_up_swiglu: inputs must be on the same device");
        CheckSameDtype(x, *weight, "gate_up_swiglu: input dtypes must match");
    }
    const auto shape = LinearWeightShape(gate_weight);
    if (shape != LinearWeightShape(up_weight)) {
        throw std::invalid_argument("gate_up_swiglu: weight shapes must match");
    }
    if (x.dim() != 2 || x.size(1) != shape[1]) {
        throw std::invalid_argument("gate_up_swiglu: expected input [M,K] and weights [N,K]");
    }
    return shape[0];
}

}  // namespace

Tensor sigmoid(const Tensor& x) {
    profile::Scope trace(profile::Tag::Sigmoid);
    // sigmoid(x) = 1 / (1 + e^(-x))
    CheckNotEmpty(x, "sigmoid: empty input");
    const bool floating = CheckGradDtype(x.dtype());
    Tensor y(x.shape(), floating ? x.dtype() : Dtype::kFloat32, x.device());
    GetKernelTable().sigmoid.call(x.device(), "sigmoid", x, y);
    if (floating && ShouldRecordGrad({&x}, y.dtype())) {
        auto node = std::make_shared<SigmoidNode>();
        node->record_inputs({x});
        node->saved_input = SavedTensor(x);
        node->saved_output = SavedTensor(y, /*is_output=*/true);
        y.set_grad_node(std::move(node));
    }
    return y;
}

Tensor silu(const Tensor& x) {
    profile::Scope trace(profile::Tag::Silu);
    // silu(x) = x / (1 + e^(-x))
    CheckNotEmpty(x, "silu: empty input");
    const bool floating = CheckGradDtype(x.dtype());
    Tensor y(x.shape(), floating ? x.dtype() : Dtype::kFloat32, x.device());
    GetKernelTable().silu.call(x.device(), "silu", x, y);
    if (floating && ShouldRecordGrad({&x}, y.dtype())) {
        auto node = std::make_shared<SiluNode>();
        node->record_inputs({x});
        node->saved_input = SavedTensor(x);
        y.set_grad_node(std::move(node));
    }
    return y;
}

Tensor swiglu(const Tensor& gate, const Tensor& up) {
    CheckNotEmpty(gate, "swiglu: empty gate");
    CheckNotEmpty(up, "swiglu: empty up");
    CheckSameShape(gate, up, "swiglu: input shapes must match");
    CheckSameDevice(gate, up, "swiglu: inputs must be on the same device");
    CheckSameDtype(gate, up, "swiglu: input dtypes must match");
    CheckFloatingDtype(gate.dtype(), "swiglu: inputs must have floating dtype");

    // 非连续视图沿用通用路径；训练复用 SiLU 和乘法的反向节点。
    if (!gate.is_contiguous() || !up.is_contiguous() || ShouldRecordGrad({&gate, &up}, gate.dtype())) {
        return silu(gate) * up;
    }

    profile::Scope trace(profile::Tag::SwiGLU);
    Tensor out(gate.shape(), gate.dtype(), gate.device());
    GetKernelTable().swiglu.call(gate.device(), "swiglu", gate, up, out);
    return out;
}

bool gate_up_swiglu_needs_up_buffer(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight) {
    CheckGateUpSwiGLUInputs(x, gate_weight, up_weight);
    return !CanFuseGateUpSwiGLU(x, gate_weight, up_weight);
}

Tensor gate_up_swiglu(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight) {
    const int width = CheckGateUpSwiGLUInputs(x, gate_weight, up_weight);
    if (!CanFuseGateUpSwiGLU(x, gate_weight, up_weight) ||
        ShouldRecordGrad({&x, &gate_weight, &up_weight}, x.dtype())) {
        const auto gate = linear(x, gate_weight);
        const auto up = linear(x, up_weight);
        return swiglu(gate, up);
    }

    profile::Scope trace(profile::Tag::GateUpSwiGLU);
    Tensor out({x.size(0), width}, x.dtype(), x.device());
    GetKernelTable().gate_up_swiglu.call(x.device(), "gate_up_swiglu", x, gate_weight, up_weight, out);
    return out;
}

Tensor& gate_up_swiglu_out(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight,
                           Tensor& out, Tensor* up_buffer) {
    const int width = CheckGateUpSwiGLUInputs(x, gate_weight, up_weight);
    const int shape[] = {x.size(0), width};
    CheckInferenceOutput(out, {shape, 2}, x.dtype(), x.device(), {&x, &gate_weight, &up_weight},
                         "gate_up_swiglu_out: invalid output");
    if (up_buffer) {
        CheckInferenceOutput(*up_buffer, out.shape(), x.dtype(), x.device(), {&x, &gate_weight, &up_weight, &out},
                             "gate_up_swiglu_out: invalid up_buffer");
    }
    if (CanFuseGateUpSwiGLU(x, gate_weight, up_weight)) {
        profile::Scope trace(profile::Tag::GateUpSwiGLU);
        out.update_version();
        GetKernelTable().gate_up_swiglu.call(x.device(), "gate_up_swiglu", x, gate_weight, up_weight, out);
        return out;
    }

    if (!up_buffer) throw std::invalid_argument("gate_up_swiglu_out: unfused projections require up_buffer");
    linear_out(x, gate_weight, out);
    linear_out(x, up_weight, *up_buffer);
    // 两次投影已经更新版本，SwiGLU 按组读完再写，原地覆盖 gate。
    profile::Scope trace(profile::Tag::SwiGLU);
    GetKernelTable().swiglu.call(x.device(), "swiglu", out, *up_buffer, out);
    return out;
}

}  // namespace mtensor
