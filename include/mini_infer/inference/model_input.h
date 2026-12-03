#pragma once

#include <cstddef>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

class ModelInputItem {
public:
    // 持有本轮的一维 Int32 token Tensor，借用该请求的 K/V 缓存 [层数, max_len, 通道]。
    // 调用方保证缓存在前向期间有效，且有足够的写入空间。
    ModelInputItem(Tensor input_ids, std::size_t kv_len, Tensor& k_cache, Tensor& v_cache,
                   bool is_decode);

    const Tensor& input_ids() const noexcept { return input_ids_; }
    std::size_t num_input_tokens() const noexcept { return input_ids_.numel(); }
    std::size_t kv_len() const noexcept { return kv_len_; }
    Tensor& k_cache() const noexcept { return *k_cache_; }
    Tensor& v_cache() const noexcept { return *v_cache_; }
    bool is_decode() const noexcept { return is_decode_; }
    bool is_prefill() const noexcept { return !is_decode_; }

private:
    Tensor input_ids_;
    std::size_t kv_len_;
    Tensor* k_cache_;
    Tensor* v_cache_;
    bool is_decode_;
};

class ModelInput {
public:
    explicit ModelInput(std::vector<ModelInputItem> items);

    const std::vector<ModelInputItem>& items() const noexcept { return items_; }
    std::size_t num_input_tokens() const;

private:
    std::vector<ModelInputItem> items_;
};

} // namespace mtensor
