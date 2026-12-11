#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "inference/scheduler.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/nn/models/model.h"
#include "mini_infer/tokenizer/tokenizer.h"

inline constexpr std::size_t kGPTBlockSize = 16;

inline mtensor::BlockManager MakeGPTBlockPool(const mtensor::CommonModelConfig& config, std::size_t num_blocks,
                                              mtensor::Device device) {
    using namespace mtensor;
    const int kv_dim = config.num_key_value_heads * config.head_dim;
    const auto block_bytes = 2 * kGPTBlockSize * config.layers * kv_dim * dtype_size(Dtype::kFloat32);
    return BlockManager(num_blocks * AlignBlockSize(device, block_bytes), kGPTBlockSize, config.layers,
                        kv_dim, Dtype::kFloat32, device);
}

inline std::string GenerateGPT(mtensor::CausalLM& model, const mtensor::Tokenizer& tokenizer,
                               const std::string& prompt, const mtensor::InferenceConfig& inference,
                               std::mt19937& rng) {
    using namespace mtensor;
    NogradNode no_grad;
    auto tokens = tokenizer.encode(prompt);
    const std::size_t prompt_length = tokens.size();
    if (prompt_length == 0) throw std::invalid_argument("Enter a prompt");
    const auto model_config = GetCommonModelConfig(model.config());
    const auto context = std::min(inference.max_seq_len, static_cast<std::size_t>(model_config.context_length));
    auto blocks = MakeGPTBlockPool(model_config, (context - 1) / kGPTBlockSize + 1, inference.device);
    Scheduler scheduler(blocks, 1, inference.max_batched_tokens);
    const int vocab = tokenizer.vocab_size();
    std::vector<double> weights(vocab);

    while (tokens.size() - prompt_length < inference.max_new_token) {
        // 窗口写满的那一轮仍可采出一个 token，下一轮从最新窗口重新计算位置。
        const auto length = std::min(context, tokens.size());
        const auto remaining = inference.max_new_token - (tokens.size() - prompt_length);
        scheduler.add_request(Request({tokens.end() - length, tokens.end()}, std::min(remaining, context - length + 1)));

        while (scheduler.has_unfinished_requests()) {
            const auto input = scheduler.schedule();
            const auto& item = input.batches().front();
            const Tensor logits = model.forward(input);
            const Tensor last = logits[logits.size(0) - 1].to(Dtype::kFloat32).to(Device::kCPU);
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
            const auto token = sample(rng);
            scheduler.update_from_output(input, ModelOutput{{{item.req_id().value(), logits, token}}});
            tokens.push_back(token);
        }
    }
    return tokenizer.decode({tokens.begin() + prompt_length, tokens.end()});
}
