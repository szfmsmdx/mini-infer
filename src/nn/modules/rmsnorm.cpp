#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/rmsnorm.h"
#include "core/profiler/profiler.h"
#include "mini_infer/ops/norm.h"

namespace mtensor {

RMSNorm::RMSNorm(int channels, float eps, Device device, std::string_view init_name, Dtype dtype)
    : Module("RMSNorm", init_name, dtype), channels_(channels), eps_(eps), device_(device) {
    init();
}

RMSNorm::RMSNorm(Tensor weight, float eps)
    : Module("RMSNorm", {}, weight.dtype()), eps_(eps), device_(weight.device()), weight_(std::move(weight)) {
    if (weight_.dim() != 1) {
        throw std::invalid_argument("RMSNorm: weight must be one-dimensional");
    }
    channels_ = weight_.size(0);
    register_parameter("weight", weight_);
}

void RMSNorm::init() {
    if (channels_ <= 0) {
        throw std::invalid_argument("RMSNorm: channels must be positive");
    }
    if (has_named_initializer()) {
        Tensor values({channels_}, dtype());
        initialize_named_weight(values);
        weight_ = values.to(device_);
    } else {
        weight_ = full({channels_}, 1.0f, dtype(), device_);
    }
    weight_.requires_grad_(true);
    register_parameter("weight", weight_);
}

Tensor RMSNorm::forward(const Tensor& x) {
    profile::Scope trace(profile::Tag::RMSNorm);
    return rms_norm(x, weight_, eps_);
}

Tensor& RMSNorm::forward_out(const Tensor& x, Tensor& out) {
    profile::Scope trace(profile::Tag::RMSNorm);
    return rms_norm_out(x, weight_, eps_, out);
}

}  // namespace mtensor
