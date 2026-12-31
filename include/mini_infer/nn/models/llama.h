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
struct LlamaBuffers;

class Llama : public CausalLM {
public:
    Llama(LlamaConfig config, Device device);
    // 绑定后，同一实例的推理串行复用激活。训练和迁移后规格不匹配时仍走普通前向。
    void prepare_buffers(BufferManager& manager, int max_tokens) override;
    Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out = nullptr) override;

private:
    // 独立的 LM Head 通过 matmul_out 写入 FP32 logits，权重必须保持二维。
    bool supports_packed_weight(const Linear& layer) const override { return &layer != lm_head_.get(); }

    std::shared_ptr<Embedding> embed_tokens_;
    std::vector<std::shared_ptr<LlamaDecoderLayer>> layers_;
    std::shared_ptr<RMSNorm> norm_;
    std::shared_ptr<Linear> lm_head_;
    std::shared_ptr<const LlamaBuffers> buffers_;
};

} // namespace mtensor
