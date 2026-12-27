#pragma once

#include <type_traits>

#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Embedding : public Module {
public:
    Embedding(int vocab_size, int channels, Device device = Device::kCPU,
              Dtype dtype = Dtype::kFloat32)
        : Embedding(vocab_size, channels, device, {}, dtype) {}
    Embedding(int vocab_size, int channels, Device device, WeightInitializer initializer,
              Dtype dtype = Dtype::kFloat32);
    template <class Name, std::enable_if_t<std::is_convertible_v<Name, std::string_view>, int> = 0>
    Embedding(int vocab_size, int channels, Name&& init_name, Device device = Device::kCPU,
              Dtype dtype = Dtype::kFloat32)
        : Module("Embedding", init_name, dtype), vocab_size_(vocab_size), channels_(channels), device_(device) { init(); }

    Tensor forward(const Tensor& indices) override;
    Tensor& forward_out(const Tensor& indices, Tensor& out);
    const Tensor& weight() const { return weight_; }

private:
    void init() override;

    int vocab_size_;
    int channels_;
    Device device_;
    WeightInitializer initializer_;
    Tensor weight_;
};

}  // namespace mtensor
