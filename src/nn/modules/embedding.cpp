#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/embedding.h"
#include "core/profiler/profiler.h"
#include "core/tensor/check.h"
#include "mini_infer/ops/embedding.h"

namespace mtensor {

Embedding::Embedding(int vocab_size, int channels, Device device, Dtype dtype)
    : Module("Embedding", dtype) {
    if (vocab_size <= 0 || channels <= 0) {
        throw std::invalid_argument("Embedding: vocab_size and channels must be positive");
    }
    CheckFloatingDtype(dtype, "Embedding requires a floating-point weight");
    Tensor weight({vocab_size, channels}, dtype, device);
    weight.requires_grad_(true);
    weight_index_ = register_parameter("weight", std::move(weight));
}

Tensor Embedding::forward(const Tensor& indices) {
    profile::Scope trace(profile::Tag::Embedding);
    return embedding(weight(), indices);
}

Tensor& Embedding::forward_out(const Tensor& indices, Tensor& out) {
    profile::Scope trace(profile::Tag::Embedding);
    return embedding_out(weight(), indices, out);
}

}  // namespace mtensor
