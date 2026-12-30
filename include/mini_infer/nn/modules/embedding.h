#pragma once

#include <cstddef>

#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Embedding : public Module {
public:
    Embedding(int vocab_size, int channels, Device device = Device::kCPU,
              Dtype dtype = Dtype::kFloat32);

    Tensor forward(const Tensor& indices) override;
    Tensor& forward_out(const Tensor& indices, Tensor& out);
    const Tensor& weight() const { return parameter(weight_index_); }

private:
    std::size_t weight_index_;
};

}  // namespace mtensor
