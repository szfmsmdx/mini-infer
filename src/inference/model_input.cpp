#include <stdexcept>
#include <utility>

#include "mini_infer/inference/model_input.h"

namespace mtensor {

ModelInputItem::ModelInputItem(Tensor input_ids, std::size_t kv_len,
                               Tensor& k_cache, Tensor& v_cache, bool is_decode)
    : input_ids_(std::move(input_ids)), kv_len_(kv_len), k_cache_(&k_cache), v_cache_(&v_cache), is_decode_(is_decode) {
    if (input_ids_.dim() != 1 || input_ids_.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("ModelInputItem input_ids must be a one-dimensional Int32 Tensor");
    }
}

ModelInput::ModelInput(std::vector<ModelInputItem> items)
    : items_(std::move(items)) {}

std::size_t ModelInput::num_input_tokens() const {
    std::size_t total = 0;
    for (const auto& item : items_) {
        total += item.num_input_tokens();
    }
    return total;
}

} // namespace mtensor
