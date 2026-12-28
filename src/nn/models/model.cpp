#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/nn/models/model.h"
#include "mini_infer/core/autograd/autograd.h"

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

Tensor CausalLM::prepare_input_ids(const ModelInput& input, Device device) const {
    const auto context_length = config().context_length;
    if (EnableGrad()) return input.pack_ids(device, context_length);
    input.validate_ids(context_length);
    return input.input_ids().to(device);
}

Tensor CausalLM::last_token_rows(const Tensor& packed, const ModelInput& input, Tensor* last_rows_buffer) {
    if (last_rows_buffer && EnableGrad()) {
        throw std::invalid_argument("last_token_rows: last_rows_buffer requires NoGradGuard");
    }
    const auto& offsets = input.cu_seqlens_q();
    const auto batch_size = input.batches().size();
    if (batch_size == 0 || packed.dim() != 2 || packed.size(0) != offsets.back()) {
        throw std::invalid_argument("last_token_rows: expected one hidden row per input token");
    }
    // 每条请求恰有一行时直接返回。单请求取末行并保留二维形状。
    if (static_cast<std::size_t>(offsets.back()) == batch_size) return packed;
    if (batch_size == 1) return packed.narrow(0, offsets.back() - 1, 1);

    // 多请求 prefill 和混合批次都可能需要收集末行。训练保留下面 stack 的反向路径。
    if (last_rows_buffer) {
        if (last_rows_buffer->empty() || last_rows_buffer->requires_grad() || last_rows_buffer->grad_node() ||
            !last_rows_buffer->is_contiguous() || last_rows_buffer->shares_storage(packed)) {
            throw std::invalid_argument("last_token_rows: expected an independent contiguous, detached buffer");
        }
        auto result = last_rows_buffer->narrow(0, 0, static_cast<int>(batch_size));
        for (int i = 0; i < result.size(0); ++i) result[i].copy_(packed[offsets[i + 1] - 1]);
        return result;
    }

    std::vector<Tensor> rows;
    rows.reserve(batch_size);
    for (std::size_t i = 0; i < batch_size; ++i) rows.push_back(packed[offsets[i + 1] - 1]);
    return stack(std::move(rows));
}

} // namespace mtensor
