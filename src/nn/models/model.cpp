#include "mini_infer/nn/models/model.h"
#include "mini_infer/nn/models/gpt.h"

namespace mtensor {

std::unique_ptr<Model> CreateModel(const ModelConfig& config, Device device) {
    return std::visit([device](const GPTConfig& gpt) -> std::unique_ptr<Model> {
        return std::make_unique<GPT>(gpt, device);
    },
                      config);
}

} // namespace mtensor
