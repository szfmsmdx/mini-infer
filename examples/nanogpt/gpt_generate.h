#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "inference/scheduler.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/nn/models/model.h"
#include "mini_infer/tokenizer/tokenizer.h"

inline mtensor::BlockManagerConfig MakeGPTBlockManagerConfig(const mtensor::InferenceConfig& inference_config,
                                                             const mtensor::CommonModelConfig& model_config,
                                                             std::size_t num_blocks) {
    using namespace mtensor;
    const int kv_dim = model_config.num_key_value_heads * model_config.head_dim;
    const auto block_bytes = 2 * inference_config.cache_config.block_size * model_config.layers * kv_dim * sizeof(float);
    const auto budget_bytes = num_blocks * AlignBlockSize(inference_config.device, block_bytes);
    return BlockManagerConfig(inference_config, model_config, budget_bytes);
}

inline std::optional<std::string> GenerateGPT(mtensor::CausalLM& model, const mtensor::Tokenizer& tokenizer,
                                              std::vector<mtensor::Tokenizer::TokenId> tokens, const mtensor::InferenceConfig& inference,
                                              const mtensor::SamplingConfig& sampling_config, std::mt19937& rng) {
    using namespace mtensor;
    NoGradGuard no_grad;
    const std::size_t prompt_length = tokens.size();
    if (prompt_length == 0) {
        std::cerr << "Enter a prompt\n";
        return std::nullopt;
    }
    const auto model_config = GetCommonModelConfig(model.config());
    const auto context = std::min(inference.max_seq_len, static_cast<std::size_t>(model_config.context_length));
    const auto num_blocks = (context - 1) / inference.cache_config.block_size + 1;
    const auto blocks = MakeGPTBlockManagerConfig(inference, model_config, num_blocks);
    Scheduler scheduler(inference.scheduler_config, blocks);
    const int vocab = tokenizer.vocab_size();
    std::vector<double> weights(vocab);

    while (tokens.size() - prompt_length < inference.max_new_token) {
        // 窗口写满的那一轮仍可采出一个 token，下一轮从最新窗口重新计算位置。
        const auto length = std::min(context, tokens.size());
        const auto remaining = inference.max_new_token - (tokens.size() - prompt_length);
        const auto submitted = scheduler.add_request({tokens.end() - length, tokens.end()}, std::min(remaining, context - length + 1));
        if (submitted.status == RequestStatus::kError) {
            std::cerr << submitted.error_message << '\n';
            return std::nullopt;
        }

        std::vector<RequestResult> results;
        while (scheduler.has_unfinished_requests()) {
            const auto input = scheduler.schedule(results);
            if (input.batches().empty()) {
                // 示例每次只提交一个请求，不可执行的 prefill 没有模型输入。
                if (!results.empty() && results.front().status == RequestStatus::kError) {
                    std::cerr << results.front().error_message << '\n';
                    return std::nullopt;
                }
                continue;
            }
            const auto& item = input.batches().front();
            const Tensor logits = model.forward(input);
            if (!item.need_sample()) {
                scheduler.update_from_output(input, ModelOutput{{{item.req_id().value(), {}, std::nullopt}}}, results);
                continue;
            }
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
            const bool is_eos = !inference.ignore_eos && sampling_config.is_eos(token);
            scheduler.update_from_output(input, ModelOutput{{{item.req_id().value(), logits, token, is_eos}}}, results);
            if (is_eos) return tokenizer.decode({tokens.begin() + prompt_length, tokens.end()});
            tokens.push_back(token);
        }
    }
    return tokenizer.decode({tokens.begin() + prompt_length, tokens.end()});
}
