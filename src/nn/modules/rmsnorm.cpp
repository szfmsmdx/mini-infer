#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/rmsnorm.h"
#include "core/profiler/profiler.h"
#include "mini_infer/ops/norm.h"

namespace mtensor {

RMSNorm::RMSNorm(int channels, float eps, Device device, Dtype dtype)
    : Module("RMSNorm", dtype), eps_(eps) {
    if (channels <= 0) {
        throw std::invalid_argument("RMSNorm: channels must be positive");
    }
    Tensor weight({channels}, dtype, device);
    weight.requires_grad_(true);
    weight_index_ = register_parameter("weight", std::move(weight));
}

RMSNorm::RMSNorm(Tensor weight, float eps)
    : Module("RMSNorm", weight.dtype()), eps_(eps) {
    if (weight.dim() != 1) {
        throw std::invalid_argument("RMSNorm: weight must be one-dimensional");
    }
    weight_index_ = register_parameter("weight", std::move(weight));
}

Tensor RMSNorm::forward(const Tensor& x) {
    profile::Scope trace(profile::Tag::RMSNorm);
    return rms_norm(x, parameter(weight_index_), eps_);
}

Tensor& RMSNorm::forward_out(const Tensor& x, Tensor& out) {
    profile::Scope trace(profile::Tag::RMSNorm);
    return rms_norm_out(x, parameter(weight_index_), eps_, out);
}

}  // namespace mtensor
