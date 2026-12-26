#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

#include "mini_infer/core/tensor/allocator.h"
#include "mini_infer/core/tensor/device.h"
#include "mini_infer/inference/model_input.h"

#define MINI_INFER_ROOT_HASH (-1)

namespace mtensor {

struct InferenceConfig;
struct ModelConfig;

struct BlockManagerConfig {
    BlockManagerConfig() = default;
    BlockManagerConfig(const InferenceConfig& inference_config, const ModelConfig& model_config,
                       std::size_t budget_bytes);

    std::size_t block_size = 0;   // 每个块容纳的 token 数。
    std::size_t budget_bytes = 0; // 设备分配预算，包含每块的对齐开销。
    int num_layers = 0;
    int kv_width = 0; // 一个 token 在本设备单层的 K 向量宽度，V 的宽度相同。
    Device device = Device::kCPU;
    Dtype kv_cache_dtype = Dtype::kFloat32;

    std::size_t block_stride_bytes() const;
};

using BlockId = std::size_t;
using BlockHash = std::int64_t;
using BatchPrefixes = std::unordered_map<BlockHash, BlockId>;

class Block {
public:
    static std::size_t block_size() noexcept { return block_size_; }
    // 用 prefix_hash 和一个整块的 token 计算前缀哈希。首块传 MINI_INFER_ROOT_HASH。
    static BlockHash hash(BlockHash prefix_hash, const std::int32_t* tokens);
    bool is_pinned() const noexcept;

private:
    friend class BlockManager;

    inline static std::size_t block_size_ = 0; // 每个块能存的 token 数，首个块池建好时设置。
    std::size_t ref_count_ = 0;
    BlockHash hash_ = -1; // -1 表示该物理块的哈希尚未确定。
    bool published_ = false;
};

// 按预算创建并持有 K/V 块。
class BlockManager {
public:
    explicit BlockManager(const BlockManagerConfig& config);
    BlockManager(const BlockManager&) = delete;
    BlockManager& operator=(const BlockManager&) = delete;

    std::size_t block_size() const noexcept;
    Device device() const noexcept { return device_; }
    // 按块表顺序返回请求持有的 KV 块地址及其元素类型。
    KVBlockTable block_table(const std::vector<BlockId>& block_ids, std::size_t kv_len) const;
    std::size_t num_blocks() const noexcept;
    std::size_t num_free_blocks() const noexcept;
    // 只统计指定块号中没有引用的块；块号不得重复。
    std::size_t num_free_blocks(const std::vector<BlockId>& block_ids) const;
    bool can_allocate(std::size_t needed_blocks) const noexcept;
    // 从池里领出 num_blocks 个块号；空闲块不足时不占用任何块。
    std::optional<std::vector<BlockId>> allocate_block(std::size_t num_blocks);

    // 引用 prefix_hits 中的整块，并从 free_blocks 中移除命中的空闲块。块号不得重复。
    void pin_block(const std::vector<BlockId>& prefix_hits);

    // 释放 id 的一次引用；引用计数归零时才归还块号。
    void release_block(BlockId id);

    // 将本轮要写满的块登记到 batch，供同批后续请求复用。
    void stage_block(BlockId id, BlockHash hash, BatchPrefixes& batch);
    void publish_block(BlockId id, BlockHash hash);
    bool is_published(BlockId id, BlockHash hash) const;
    std::optional<BlockId> match_block(BlockHash hash) const;

private:
    Device device_;
    Dtype kv_cache_dtype_;
    std::size_t block_stride_bytes_;
    DataPtr storage_;           // 整个 KV 池只分配一次，页起点由块号和字节步长计算。
    std::vector<Block> blocks_; // BlockId 是块在池中的固定下标。
    std::deque<BlockId> free_blocks;

    /**
     * 同一前缀可能对应多个物理块：
     * 1. Decode：前缀相同的请求追加相同的 token，分别写满各自的尾块。
     * 2. Prefill：prompt 恰好整块对齐时，为获取 logits 需要重算最后一块。
     */
    std::unordered_multimap<BlockHash, BlockId> hash_to_id;
};

} // namespace mtensor
