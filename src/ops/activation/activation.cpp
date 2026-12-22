#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/activation.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "mini_infer/core/autograd/autograd.h"
#include "core/tensor/check.h"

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

Tensor gate_up_swiglu(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight) {
    CheckNotEmpty(x, "gate_up_swiglu: empty input");
    CheckFloatingDtype(x.dtype(), "gate_up_swiglu: inputs must have floating dtype");
    for (const auto* weight : {&gate_weight, &up_weight}) {
        CheckNotEmpty(*weight, "gate_up_swiglu: empty weight");
        CheckSameDevice(x, *weight, "gate_up_swiglu: inputs must be on the same device");
        CheckSameDtype(x, *weight, "gate_up_swiglu: input dtypes must match");
    }
    CheckSameShape(gate_weight, up_weight, "gate_up_swiglu: weight shapes must match");
    if (x.dim() != 2 || gate_weight.dim() != 2 || x.size(1) != gate_weight.size(1)) {
        throw std::invalid_argument("gate_up_swiglu: expected input [M,K] and weights [N,K]");
    }

    // CUDA 沿 K 每次读 8 个 BF16，向量偏移还要能覆盖相隔 8 行的两次读取。
    const int m = x.size(0), k = x.size(1), n = gate_weight.size(0);
    const auto aligned = [k](const Tensor& t) {
        // 单行视图的 is_contiguous() 会忽略行步幅，可能和 matmul 选用不同的归约路径。
        const auto stride = t.stride();
        return stride[0] == static_cast<std::size_t>(k) && stride[1] == 1 &&
               reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    const bool fuse = x.device() == Device::kCUDA && x.dtype() == Dtype::kBFloat16 &&
                      m > 0 && m <= 48 * 65535 && n > 0 && n % 16 == 0 && k >= 64 && k % 32 == 0 &&
                      static_cast<std::size_t>(std::max(m, 9)) * (k / 8) <= std::numeric_limits<int>::max() &&
                      aligned(x) && aligned(gate_weight) && aligned(up_weight) &&
                      !ShouldRecordGrad({&x, &gate_weight, &up_weight}, x.dtype());
    if (!fuse) {
        const auto gate = x.matmul(gate_weight.transpose(0, 1));
        const auto up = x.matmul(up_weight.transpose(0, 1));
        return swiglu(gate, up);
    }

    profile::Scope trace(profile::Tag::GateUpSwiGLU);
    Tensor out({m, n}, x.dtype(), x.device());
    GetKernelTable().gate_up_swiglu.call(x.device(), "gate_up_swiglu", x, gate_weight, up_weight, out);
    return out;
}

}  // namespace mtensor
