#pragma once

#include <cstddef>
#include <optional>

#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Linear : public Module {
public:
    // 按尺寸创建可训练参数，默认使用 Float32。
    Linear(int in_features, int out_features, bool bias = true, Device device = Device::kCPU,
           Dtype dtype = Dtype::kFloat32);
    // 避免旧的初始化器名称被隐式转换为 bias=true。
    Linear(int, int, const char*, Device = Device::kCPU, Dtype = Dtype::kFloat32) = delete;

    // weight: [out_features, in_features]；可选 bias: [out_features]。
    explicit Linear(Tensor weight, std::optional<Tensor> bias = std::nullopt);

    // x: [batch, in_features] -> [batch, out_features]
    Tensor forward(const Tensor& x) override;
    // 无偏置投影的推理入口。NoGradGuard 下直接写入调用方提供的连续输出。
    Tensor& forward_out(const Tensor& x, Tensor& out);
    const Tensor& weight() const { return parameter(weight_index_); }
    bool has_bias() const noexcept { return bias_index_.has_value(); }

private:
    void convert_parameter(Tensor& parameter, Device device, Dtype dtype) const override;

    std::size_t weight_index_;
    std::optional<std::size_t> bias_index_;
};

}  // namespace mtensor
