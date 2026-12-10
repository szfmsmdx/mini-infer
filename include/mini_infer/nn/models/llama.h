#pragma once

#include <memory>
#include <vector>

#include "mini_infer/config/model_config/llama_config.h"
#include "mini_infer/nn/models/model.h"
#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/nn/modules/rmsnorm.h"

namespace mtensor {

class LlamaDecoderLayer;

class Llama : public CausalLM {
public:
    Llama(LlamaConfig config, Device device);
    ModelConfig config() const override { return config_; }
    Tensor forward(const ModelInput& input) override;

private:
    LlamaConfig config_;
    std::shared_ptr<Embedding> embed_tokens_;
    std::vector<std::shared_ptr<LlamaDecoderLayer>> layers_;
    std::shared_ptr<RMSNorm> norm_;
    std::shared_ptr<Linear> lm_head_;
};

} // namespace mtensor
