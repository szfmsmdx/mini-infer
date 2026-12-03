#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "mini_infer/config/model_config.h"
#include "mini_infer/nn/models/model.h"
#include "mini_infer/nn/models/layers/simple_decoder_layer.h"
#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/nn/modules/rmsnorm.h"

namespace mtensor {

class GPT : public CausalLM {
public:
    GPT(GPTConfig config, Device device, std::uint32_t seed = 1337);

    // 每条序列的本轮 token 数相同，历史长度独立。单序列返回 [S, V]，批量返回 [B, S, V]。
    Tensor forward(const ModelInput& input) override;
    ModelConfig config() const override { return config_; }

private:
    GPT(GPTConfig config, Device device, std::mt19937 rng);

    GPTConfig config_;
    std::shared_ptr<Embedding> token_embedding_;
    std::vector<std::shared_ptr<SimpleDecoderLayer>> decoder_layers_;
    std::shared_ptr<RMSNorm> final_norm_;
};

}  // namespace mtensor
