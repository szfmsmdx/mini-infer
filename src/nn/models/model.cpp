#include <cstddef>
#include <utility>
#include <vector>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

Model::Model(std::string name, std::unique_ptr<ModelConfig> config)
    : Module(std::move(name), {}, config->dtype), config_(std::move(config)) {
    config_->validate();
}

Model& Model::to_(Dtype dtype) {
    Module::to_(dtype);
    config_->dtype = dtype;
    return *this;
}

Model& Model::to_(Device device, Dtype dtype) {
    Module::to_(device, dtype);
    config_->dtype = dtype;
    return *this;
}

Tensor CausalLM::last_token_rows(const Tensor& packed, const ModelInput& input) {
    const auto& offsets = input.cu_seqlens_q();
    const auto batch_size = input.batches().size();
    // 纯 decode 已经每条一行；单序列 prefill 直接借用末行，保留二维形状。
    if (static_cast<std::size_t>(offsets.back()) == batch_size) return packed;
    if (batch_size == 1) return packed.narrow(0, offsets.back() - 1, 1);

    std::vector<Tensor> rows;
    rows.reserve(batch_size);
    for (std::size_t i = 0; i < batch_size; ++i) rows.push_back(packed[offsets[i + 1] - 1]);
    return stack(std::move(rows));
}

} // namespace mtensor
