#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>

#include "gpt_generate.h"
#include "mini_infer/config/model_config/gpt_config.h"
#include "../tokenizer/gpt2_fixture.h"

namespace {
using namespace mtensor;

class SampleModel final : public CausalLM {
public:
    SampleModel()
        : CausalLM("SampleModel", std::make_unique<GPTConfig>(4, 4, 2, 1, 1)) {}

    Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out) override {
        if (!last_only || input.batches().size() != 1) {
            throw std::runtime_error("Chat generation must request only the last logits row");
        }
        Tensor logits = logits_out ? *logits_out : Tensor({1, 4}, Dtype::kBFloat16);
        logits.zero_();
        logits[0][1].fill_(100.0f);
        return logits;
    }
};
} // namespace

int main() {
    SampleModel model;
    const auto tokenizer = MakeGPT2Tokenizer({{"a", 0}, {"b", 1}, {"c", 2}, {"d", 3}});
    const auto prompt = tokenizer.encode("aa");
    mtensor::InferenceConfig inference_config;
    inference_config.scheduler_config.max_batch_size = 1;
    mtensor::SamplingConfig sampling_config;
    inference_config.max_new_token = 1;
    std::mt19937 rng(42);
    if (GenerateGPT(model, tokenizer, prompt, inference_config, sampling_config, rng) != "b") {
        std::cerr << "Chat sampler must read the last BF16 logits row as FP32\n";
        return 1;
    }
    inference_config.max_new_token = 4;
    sampling_config.eos_token_ids = {1};
    if (GenerateGPT(model, tokenizer, prompt, inference_config, sampling_config, rng) != "") {
        std::cerr << "The first sampled EOS must stop generation without returning its text\n";
        return 1;
    }
    inference_config.ignore_eos = true;
    if (GenerateGPT(model, tokenizer, prompt, inference_config, sampling_config, rng) != "bbbb") {
        std::cerr << "Ignoring EOS must preserve every sampled token up to the generation limit\n";
        return 1;
    }
    inference_config.scheduler_config.max_batched_tokens = 1;
    if (GenerateGPT(model, tokenizer, prompt, inference_config, sampling_config, rng).has_value()) {
        std::cerr << "A failed prefill must not return a successful empty generation\n";
        return 1;
    }
    inference_config.scheduler_config.chunk_size = 1;
    if (GenerateGPT(model, tokenizer, prompt, inference_config, sampling_config, rng) != "bbbb") {
        std::cerr << "Only the final prefill chunk should sample a token\n";
        return 1;
    }
}
