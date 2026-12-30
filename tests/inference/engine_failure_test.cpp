#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>

#include "mini_infer/inference/engine.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/nn/models/gpt.h"
#include "core/runtime/memory.h"
#include "../models/weight_init_fixture.h"

namespace mtensor {

struct FailingGPT : GPT {
    using GPT::GPT;

    Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out) override {
        auto logits = GPT::forward(input, last_only, logits_out);
        if (input.profile_block_size()) return logits;

        // KV 已写入，但本轮还未提交。测试接管 terminate，避免生成 dump。
        std::set_terminate([] { std::_Exit(0); });
        throw std::runtime_error("Injected forward failure");
    }
};

// 仅本测试替换静态库中的模型加载函数。
std::unique_ptr<CausalLM> LoadCausalLM(const ModelConfig& config, Device device, const LoadConfig&) {
    auto model = std::make_unique<FailingGPT>(dynamic_cast<const GPTConfig&>(config), device);
    InitializeGPT(*model, 1337);
    return model;
}

} // namespace mtensor

int main() {
    using namespace mtensor;
    InferenceConfig config;
    config.scheduler_config.max_batch_size = 1;
    config.cache_config = {4, 65536.0 / AvailableDeviceMemoryBytes(config.device)};
    Engine engine(config, GPTConfig{32, 6, 8, 2, 2});
    engine.submit({1, 2}, 1);
    static_assert(noexcept(engine.step()));
    engine.step();
    return 1; // 前向失败后，step 不应返回。
}
