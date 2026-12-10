#pragma once

#include <memory>

#include "mini_infer/nn/modules/module.h"
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/nn/modules/rmsnorm.h"

namespace mtensor {

class ModelInput;

class SimpleDecoderLayer : public Module {
public:
    SimpleDecoderLayer(int channels, int heads, float norm_eps, int kv_cache_slot,
                       Device device = Device::kCPU,
                       const WeightInitializer& initializer = {},
                       const WeightInitializer& residual_initializer = {}, Dtype dtype = Dtype::kFloat32);

    // 分页 Attention 使用 [total_tokens, channels]。
    Tensor forward(const Tensor& x, const ModelInput& input);

private:
    int heads_;
    int kv_cache_slot_;
    std::shared_ptr<RMSNorm> attention_norm_;
    std::shared_ptr<Linear> q_;
    std::shared_ptr<Linear> k_;
    std::shared_ptr<Linear> v_;
    std::shared_ptr<Linear> attention_projection_;
    std::shared_ptr<RMSNorm> mlp_norm_;
    std::shared_ptr<Linear> expand_;
    std::shared_ptr<Linear> contract_;
};

}  // namespace mtensor
