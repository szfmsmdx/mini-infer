#include <chrono>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/inference/async_engine.h"
#include "mini_infer/inference/engine.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/nn/models/gpt.h"
#include "core/runtime/memory.h"
#include "../models/weight_init_fixture.h"

namespace mtensor {

struct FailingGPT : GPT {
    using GPT::GPT;

    Tensor forward(const ModelInput& input, bool last_only, Tensor* logits_out) override {
        // 单独调用 step() 做 prefill 时，应直接沿用调用线程的环境。
        if (!input.profile_block_size() && !input.batches().front().need_sample()) {
            if (ScopedEnvironment::default_seed() != 77) throw std::runtime_error("step replaced the caller environment");
            return GPT::forward(input, last_only, logits_out);
        }
        if (ScopedEnvironment::default_seed() != 42) throw std::runtime_error("Missing environment during forward");
        auto logits = GPT::forward(input, last_only, logits_out);
        if (input.profile_block_size()) return logits;

        // KV 已写入，但本轮还未提交。测试接管 terminate，避免生成 dump。
        std::set_terminate([] { std::_Exit(0); });
        throw std::runtime_error("Injected forward failure");
    }
};

// 仅本测试替换静态库中的模型加载函数。
std::unique_ptr<CausalLM> LoadCausalLM(const ModelConfig& config, Device device, const LoadConfig&) {
    if (ScopedEnvironment::default_seed() != 42) throw std::runtime_error("Missing environment before model construction");
    auto model = std::make_unique<FailingGPT>(dynamic_cast<const GPTConfig&>(config), device);
    InitializeGPT(*model, 1337);
    return model;
}

} // namespace mtensor

int main(int argc, char** argv) {
    using namespace mtensor;
    InferenceConfig config;
    config.runtime_config.seed = 42;
    config.scheduler_config.max_batch_size = 1;
    config.cache_config = {4, 65536.0 / AvailableDeviceMemoryBytes(config.device)};
    if (argc == 2 && std::string_view(argv[1]) == "async") {
        ScopedEnvironment caller(config.device, {77, 1});
        AsyncEngine engine(config, GPTConfig{32, 6, 8, 2, 2});
        if (ScopedEnvironment::default_seed() != 77) return 1;
        // 推理线程应在自己的环境中执行 forward，再由注入的异常触发 terminate。
        const auto response = engine.submit({1, 2}, 1);
        std::vector<RequestResult> results;
        while (response->wait_for(results, std::chrono::seconds(5))) {
            if (results.back().is_finished()) return 1;
        }
        return 1;
    }
    Engine engine(config, GPTConfig{32, 6, 8, 2, 2});
    if (ScopedEnvironment::is_active(config.device)) return 1;
    ScopedEnvironment caller(config.device, {77, 1});
    engine.submit({3, 4}, 0);
    const auto prefill = engine.step();
    if (prefill.size() != 1 || prefill.front().status != RequestStatus::kSuccess) return 1;
    engine.submit({1, 2}, 1);
    static_assert(noexcept(engine.step()));
    engine.run();
    return 1; // 前向失败后，step 不应返回。
}
