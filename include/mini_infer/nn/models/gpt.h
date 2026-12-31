#pragma once

#include <memory>
#include <vector>

#include "mini_infer/config/model_config/gpt_config.h"
#include "mini_infer/nn/models/model.h"
#include "mini_infer/nn/models/layers/simple_decoder_layer.h"
#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/nn/modules/rmsnorm.h"

namespace mtensor {

class GPT : public CausalLM {
public:
    GPT(GPTConfig config, Device device);

    Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out = nullptr) override;

private:
    // 输出层复用词嵌入，所有 Linear 都是解码层内的投影。
    bool supports_packed_weight(const Linear&) const override { return true; }

    std::shared_ptr<Embedding> token_embedding_;
    std::vector<std::shared_ptr<SimpleDecoderLayer>> decoder_layers_;
    std::shared_ptr<RMSNorm> final_norm_;
};

}  // namespace mtensor
