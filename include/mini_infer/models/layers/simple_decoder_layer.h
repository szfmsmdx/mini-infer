#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "mini_infer/modules/module.h"
#include "mini_infer/modules/linear.h"
#include "mini_infer/modules/rmsnorm.h"
#include "mini_infer/ops/attention.h"

namespace mtensor {

class ModelInput;

class SimpleDecoderLayer : public Module {
public:
    SimpleDecoderLayer(int channels, int heads, float norm_eps, int kv_cache_slot,
                       Device device = Device::kCPU,
                       const WeightInitializer& initializer = {},
                       const WeightInitializer& residual_initializer = {});

    Tensor forward(const Tensor& x, Tensor& k_cache, Tensor& v_cache, std::size_t kv_len);
    Tensor forward(const Tensor& x, const ModelInput& input);

private:
    Tensor forward_batch(const Tensor& x, std::vector<AttentionCache>& caches);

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
