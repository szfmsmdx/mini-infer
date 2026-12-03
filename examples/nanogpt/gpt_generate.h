#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/config/inference_config.h"
#include "mini_infer/io/checkpoint.h"

inline std::string GenerateGPT(mtensor::CausalLM& model, const mtensor::Tokenizer& tokenizer,
                               const std::string& prompt, const mtensor::InferenceConfig& inference,
                               std::mt19937& rng) {
    using namespace mtensor;
    NogradNode no_grad;
    auto tokens = tokenizer.encode(prompt);
    const std::size_t prompt_length = tokens.size();
    if (prompt_length == 0) throw std::invalid_argument("Enter a prompt");
    const auto dims = ModelDimensions(model.config());
    const int context = static_cast<int>(std::min(inference.max_seq_len, static_cast<std::size_t>(dims.context_length)));
    Tensor k_cache({dims.layers, context, dims.channels}, Dtype::kFloat32, inference.device);
    Tensor v_cache({dims.layers, context, dims.channels}, Dtype::kFloat32, inference.device);
    const int vocab = tokenizer.vocab_size();
    std::vector<double> weights(vocab);

    int cached = 0;
    for (std::size_t i = 0; i < inference.max_new_token; ++i) {
        // 窗口满时重做最新窗口的 prefill，RoPE 位置从 0 重新编号。
        if (cached == context) cached = 0;
        const bool prefill = cached == 0;
        const int length = prefill ? static_cast<int>(std::min<std::size_t>(context, tokens.size())) : 1;
        const Tensor input(tokens.data() + tokens.size() - length, {length}, Dtype::kInt32, inference.device);
        const ModelInput model_input({ModelInputItem(input, cached, k_cache, v_cache, !prefill)});
        const Tensor last = model.forward(model_input)[length - 1].to(Device::kCPU);
        cached += length;
        const auto* scores = static_cast<const float*>(last.data_ptr());
        const float max_score = *std::max_element(scores, scores + vocab);
        double total = 0.0;
        for (int token = 0; token < vocab; ++token) {
            weights[token] = std::exp(scores[token] - max_score);
            total += weights[token];
        }
        if (!std::isfinite(total) || total <= 0.0) {
            throw std::runtime_error("Invalid logits during generation");
        }
        std::discrete_distribution<std::int32_t> sample(weights.begin(), weights.end());
        tokens.push_back(sample(rng));
    }
    return tokenizer.decode({tokens.begin() + prompt_length, tokens.end()});
}
