#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/nn/models/llama.h"

// 保留原 GPT 的随机数顺序和残差投影缩放，供 checkpoint 和分页前向对照。
inline void InitializeGPT(mtensor::GPT& model, std::uint32_t seed) {
    using namespace mtensor;
    std::mt19937 rng(seed);
    const int layers = model.config().layers;
    const auto residual = weight_init::make_normal_initializer(rng, 0.02f / std::sqrt(2.0f * layers));
    std::vector<ModuleWeightInit> initializers{
        {"", weight_init::make_normal_initializer(rng, 0.02f)},
        {"final_norm", WeightInitKind::kOnes},
    };
    for (int i = 0; i < layers; ++i) {
        const auto prefix = "decoder_" + std::to_string(i) + ".";
        initializers.push_back({prefix + "attention_norm", WeightInitKind::kOnes});
        initializers.push_back({prefix + "mlp_norm", WeightInitKind::kOnes});
        initializers.push_back({prefix + "attention_projection", residual});
        initializers.push_back({prefix + "contract", residual});
    }
    model.initialize_weights(initializers);
}

inline void InitializeLlama(mtensor::Llama& model) {
    using namespace mtensor;
    std::mt19937 rng(1337);
    const auto projection = [&rng](Tensor& values) {
        weight_init::kaiming_uniform_(values.data_ptr(), values.dtype(), rng, values.size(1), values.size(0),
                                      std::sqrt(5.0));
    };
    std::vector<ModuleWeightInit> initializers{
        {"", projection},
        {"model.embed_tokens", WeightInitKind::kNormal},
        {"model.norm", WeightInitKind::kOnes},
    };
    for (int i = 0; i < model.config().layers; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".";
        initializers.push_back({prefix + "input_layernorm", WeightInitKind::kOnes});
        initializers.push_back({prefix + "post_attention_layernorm", WeightInitKind::kOnes});
    }
    model.initialize_weights(initializers);
}
