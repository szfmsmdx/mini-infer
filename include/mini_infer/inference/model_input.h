#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 每批共用一种 KV 类型。页地址借用块池存储，须非空且按 4 字节对齐。
struct KVBlockTable {
    Dtype dtype = Dtype::kFloat32;
    std::vector<void*> addresses;
};

class ModelInputItem {
public:
    // 按 token 顺序借用当前模型的 KV 块，直到 forward 完成。
    ModelInputItem(Tensor input_ids, std::size_t kv_len, KVBlockTable blocks,
                   bool is_decode, std::optional<std::size_t> req_id = std::nullopt,
                   bool need_sample = false);

    const Tensor& input_ids() const noexcept { return input_ids_; }
    std::size_t num_input_tokens() const noexcept { return input_ids_.numel(); }
    std::size_t kv_len() const noexcept { return kv_len_; }
    const KVBlockTable& block_table() const noexcept { return blocks_; }
    const std::vector<void*>& block_addresses() const noexcept { return blocks_.addresses; }
    bool is_decode() const noexcept { return is_decode_; }
    bool is_prefill() const noexcept { return !is_decode_; }
    std::optional<std::size_t> req_id() const noexcept { return req_id_; }
    bool need_sample() const noexcept { return need_sample_; }

private:
    Tensor input_ids_;
    std::size_t kv_len_;
    bool is_decode_;
    KVBlockTable blocks_;
    std::optional<std::size_t> req_id_;
    bool need_sample_;
};

class ModelInput {
public:
    explicit ModelInput(std::vector<ModelInputItem> batches);

    Tensor pack_ids(Device device, std::size_t context_length) const;
    const std::vector<ModelInputItem>& batches() const noexcept { return batches_; }
    // 分页批次的输入 token 累积偏移：[0, len_0, len_0+len_1, ...]。
    const std::vector<int>& cu_seqlens_q() const noexcept { return cu_seqlens_q_; }
    // 每个 token 的绝对位置。只读 Int32 向量，同一步的各层共用。
    const Tensor& position_ids(Device device) const;
    int max_kv_len() const noexcept { return max_kv_len_; }
    bool has_history() const noexcept { return has_history_; }
    Dtype kv_cache_dtype() const noexcept { return blocks_.dtype; }
    const std::vector<void*>& block_addresses() const noexcept { return blocks_.addresses; }
    const std::vector<std::size_t>& block_starts() const noexcept { return block_starts_; }
    // 同一步的各层共用页表。校验后返回每块容量；设备指针只在本批次内有效。
    std::size_t validate_blocks(bool record_grad) const;
    std::pair<void* const*, const std::size_t*> block_tables(Device device) const;
    // 非零仅用于 Worker 的无 KV 试跑；给分页后端计算页表大小。
    std::size_t profile_block_size() const noexcept { return profile_block_size_; }

private:
    friend class Worker;
    struct BlockCache;
    std::shared_ptr<BlockCache> block_cache_;
    std::size_t profile_block_size_ = 0;
    std::vector<ModelInputItem> batches_;
    std::vector<int> cu_seqlens_q_;
    Tensor position_ids_;
    int max_kv_len_ = 0; // 包含本轮输入。
    bool has_history_ = false;
    KVBlockTable blocks_;                   // 按批次顺序借用各请求的 KV 块基地址。
    std::vector<std::size_t> block_starts_; // 各 token 所属请求在块地址表中的起点。
};

} // namespace mtensor
