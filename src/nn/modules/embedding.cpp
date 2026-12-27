#include <random>
#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/embedding.h"
#include "core/profiler/profiler.h"
#include "mini_infer/ops/embedding.h"
#include "mini_infer/nn/modules/weight_init.h"

namespace mtensor {

Embedding::Embedding(int vocab_size, int channels, Device device, WeightInitializer initializer, Dtype dtype)
    : Module("Embedding", {}, dtype), vocab_size_(vocab_size), channels_(channels), device_(device),
      initializer_(std::move(initializer)) {
    init();
}

void Embedding::init() {
    if (vocab_size_ <= 0 || channels_ <= 0) {
        throw std::invalid_argument("Embedding: vocab_size and channels must be positive");
    }

    Tensor values({vocab_size_, channels_}, dtype());
    if (initializer_) {
        initializer_(values);
        initializer_ = {};
    } else if (has_named_initializer()) {
        initialize_named_weight(values, channels_, vocab_size_);
    } else {
        thread_local std::mt19937 rng(std::random_device{}());
        weight_init::normal_(values.data_ptr(), values.dtype(), values.numel(), rng);
    }
    weight_ = values.to(device_);
    weight_.requires_grad_(true);
    register_parameter("weight", weight_);
}

Tensor Embedding::forward(const Tensor& indices) {
    profile::Scope trace(profile::Tag::Embedding);
    return embedding(weight_, indices);
}

Tensor& Embedding::forward_out(const Tensor& indices, Tensor& out) {
    profile::Scope trace(profile::Tag::Embedding);
    return embedding_out(weight_, indices, out);
}

}  // namespace mtensor
