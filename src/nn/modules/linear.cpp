#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/linear.h"
#include "core/profiler/profiler.h"
#include "core/tensor/check.h"
#include "mini_infer/ops/matmul.h"
#include "ops/matmul/linear_weight.h"

namespace mtensor {

Linear::Linear(int in_features, int out_features, bool bias, Device device, Dtype dtype)
    : Module("Linear", dtype) {
    if (in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument("Linear: in_features and out_features must be positive");
    }
    CheckFloatingDtype(dtype, "Linear requires a floating-point weight");
    Tensor weight({out_features, in_features}, dtype, device);
    weight.requires_grad_(true);
    weight_index_ = register_parameter("weight", std::move(weight));
    if (bias) {
        Tensor bias_values({out_features}, dtype, device);
        bias_values.requires_grad_(true);
        bias_index_ = register_parameter("bias", std::move(bias_values));
    }
}

Linear::Linear(Tensor weight, std::optional<Tensor> bias)
    : Module("Linear", weight.dtype()) {
    if (weight.dim() != 2) {
        throw std::invalid_argument("Linear: weight must have shape [out_features, in_features]");
    }
    if (bias && (bias->dim() != 1 || bias->size(0) != weight.size(0))) {
        throw std::invalid_argument("Linear: bias must have shape [out_features]");
    }
    weight_index_ = register_parameter("weight", std::move(weight));
    if (bias) bias_index_ = register_parameter("bias", std::move(*bias));
}

void Linear::convert_parameter(Tensor& parameter, Device device, Dtype dtype) const {
    if (&parameter == &weight()) {
        ConvertLinearWeight(parameter, device, dtype);
    } else {
        parameter.to_(device, dtype);
    }
}

Tensor Linear::forward(const Tensor& x) {
    profile::Scope trace(profile::Tag::Linear);
    Tensor y = linear(x, weight());
    if (bias_index_) return y + parameter(*bias_index_);
    return y;
}

Tensor& Linear::forward_out(const Tensor& x, Tensor& out) {
    profile::Scope trace(profile::Tag::Linear);
    if (has_bias()) throw std::invalid_argument("Linear::forward_out requires a bias-free projection");
    return linear_out(x, weight(), out);
}

}  // namespace mtensor
