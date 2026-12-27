#pragma once

#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class RMSNorm : public Module {
public:
    RMSNorm(int channels, float eps, Device device = Device::kCPU, Dtype dtype = Dtype::kFloat32)
        : RMSNorm(channels, eps, device, {}, dtype) {}
    RMSNorm(int channels, float eps, Device device, std::string_view init_name, Dtype dtype = Dtype::kFloat32);
    RMSNorm(Tensor weight, float eps);
    Tensor forward(const Tensor& x) override;
    Tensor& forward_out(const Tensor& x, Tensor& out);

private:
    void init() override;

    int channels_;
    float eps_;
    Device device_;
    Tensor weight_;
};

}  // namespace mtensor
