#pragma once

#include <optional>
#include <type_traits>

#include "mini_infer/nn/modules/module.h"

namespace mtensor {

class Linear : public Module {
public:
    // 按尺寸创建可训练参数，默认使用 Float32。
    Linear(int in_features, int out_features, bool bias = true, Device device = Device::kCPU,
           Dtype dtype = Dtype::kFloat32)
        : Linear(in_features, out_features, bias, device, {}, dtype) {}
    Linear(int in_features, int out_features, bool bias, Device device, WeightInitializer initializer,
           Dtype dtype = Dtype::kFloat32);

    // Linear(in, out, "normal")；限制参数类型，避免字符串字面量被当作 bias=true。
    template <class Name, std::enable_if_t<std::is_convertible_v<Name, std::string_view>, int> = 0>
    Linear(int in_features, int out_features, Name&& init_name, bool bias = true, Device device = Device::kCPU,
           Dtype dtype = Dtype::kFloat32)
        : Module("Linear", init_name, dtype), in_features_(in_features), out_features_(out_features),
          use_bias_(bias), device_(device) { init(); }

    // weight: [out_features, in_features]；可选 bias: [out_features]。
    explicit Linear(Tensor weight, std::optional<Tensor> bias = std::nullopt);

    // x: [batch, in_features] -> [batch, out_features]
    Tensor forward(const Tensor& x) override;
    // 无偏置投影的推理入口。NoGradGuard 下直接写入调用方提供的连续输出。
    Tensor& forward_out(const Tensor& x, Tensor& out);
    const Tensor& weight() const { return weight_; }

private:
    void init() override;
    void register_parameters();

    int in_features_;
    int out_features_;
    bool use_bias_;
    Device device_;
    WeightInitializer initializer_;
    Tensor weight_;
    std::optional<Tensor> bias_;
};

}  // namespace mtensor
