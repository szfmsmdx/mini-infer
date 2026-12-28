#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 页地址借用块池存储，须非空且按 4 字节对齐。复制地址表不会迁移 KV 页。
struct KVBlockTable {
    KVBlockTable() = default;
    // 手动传入页地址时必须指定块池设备，不能从 Token ID 的设备推断。
    KVBlockTable(Dtype dtype, std::vector<void*> addresses, Device device)
        : dtype(dtype), addresses(std::move(addresses)), device(device) {}

    Dtype dtype = Dtype::kFloat32;
    std::vector<void*> addresses;
    Device device = Device::kCPU;
};

// 每条请求只记录本轮长度和调度信息，token ID 由 ModelInput 整批持有。
class ModelInputItem {
public:
    ModelInputItem(std::size_t num_input_tokens, std::size_t kv_len, KVBlockTable blocks,
                   bool is_decode, std::optional<std::size_t> req_id = std::nullopt,
                   bool need_sample = false);

    std::size_t num_input_tokens() const noexcept { return num_input_tokens_; }
    std::size_t kv_len() const noexcept { return kv_len_; }
    const KVBlockTable& block_table() const noexcept { return blocks_; }
    const std::vector<void*>& block_addresses() const noexcept { return blocks_.addresses; }
    bool is_decode() const noexcept { return is_decode_; }
    bool is_prefill() const noexcept { return !is_decode_; }
    std::optional<std::size_t> req_id() const noexcept { return req_id_; }
    bool need_sample() const noexcept { return need_sample_; }

private:
    std::size_t num_input_tokens_;
    std::size_t kv_len_;
    bool is_decode_;
    KVBlockTable blocks_;
    std::optional<std::size_t> req_id_;
    bool need_sample_;
};

class ModelInput {
public:
    // 手动组批时允许各段来自不同设备或非连续视图。构造完成后不保留这些句柄。
    struct Sequence {
        Tensor input_ids;
        std::size_t kv_len;
        KVBlockTable blocks;
        bool is_decode;
        std::optional<std::size_t> req_id = std::nullopt;
        bool need_sample = false;
    };

    explicit ModelInput(std::vector<Sequence> sequences);
    // ID 已按请求顺序连续排列。接管整批 Tensor，避免拆成视图后再拼接。
    ModelInput(std::vector<ModelInputItem> batches, Tensor input_ids);

    // 第 i 条请求的 ID 在 [cu_seqlens_q()[i], cu_seqlens_q()[i + 1])。
    const Tensor& input_ids() const noexcept { return input_ids_; }
    const std::vector<ModelInputItem>& batches() const noexcept;
    const std::vector<int>& cu_seqlens_q() const noexcept;

    // 使用前核对整批 ID 的类型及每条请求的上下文长度。
    void validate_ids(std::size_t context_length) const;
    // 返回指定设备上的独立快照，即使原始 ID 已在该设备上。
    Tensor pack_ids(Device device, std::size_t context_length) const;
    // 每个 token 的绝对位置。只读 Int32 向量，同一步的各层共用。
    const Tensor& position_ids(Device device) const;
    int max_kv_len() const noexcept;
    bool has_history() const noexcept;
    Dtype kv_cache_dtype() const noexcept;
    Device kv_cache_device() const noexcept;
    const std::vector<void*>& block_addresses() const noexcept;
    const std::vector<std::size_t>& block_starts() const noexcept;
    // 同一步的各层共用页表。校验后返回每块容量；设备指针只在本批次内有效。
    std::size_t validate_blocks(bool record_grad) const;
    std::pair<void* const*, const std::size_t*> block_tables(Device device) const;
    // 非零仅用于 Worker 的无 KV 试跑；给分页后端计算页表大小。
    std::size_t profile_block_size() const noexcept { return profile_block_size_; }

private:
    friend class Worker;
    // 返回值借用 Worker 上传区的有效部分，只供本轮前向使用。
    ModelInput upload_ids(Tensor& buffer, std::size_t context_length) const;

    // Worker 给模型传递一个设备端 ID 视图，原批次保留 CPU ID。二者共享只读元数据及设备缓存。
    struct Batch;
    std::shared_ptr<Batch> batch_;
    Tensor input_ids_;
    std::size_t profile_block_size_ = 0;
};

} // namespace mtensor
