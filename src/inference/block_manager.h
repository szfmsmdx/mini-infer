#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

#include "mini_infer/core/tensor/allocator.h"
#include "mini_infer/core/tensor/device.h"

namespace mtensor {

struct InferenceConfig;
struct CommonModelConfig;

struct BlockManagerConfig {
    BlockManagerConfig() = default;
    BlockManagerConfig(const InferenceConfig& inference_config, const CommonModelConfig& model_config,
                       std::size_t budget_bytes);

    std::size_t block_size = 0;   // 每个块容纳的 token 数。
    std::size_t budget_bytes = 0; // 设备分配预算，包含每块的对齐开销。
    int num_layers = 0;
    int kv_width = 0; // 一个 token 在本设备单层的 K 向量宽度，V 的宽度相同。
    Device device = Device::kCPU;
};

using BlockId = std::size_t;

class Block {
public:
    explicit Block(BlockId id)
        : id_(id) {}
    BlockId id() const noexcept { return id_; }
    std::size_t cur_token() const noexcept { return token_ids_.size(); }
    static std::size_t block_size() noexcept { return block_size_; }
    bool is_full() const noexcept { return block_size_ != 0 && cur_token() == block_size_; }
    // 用前驱哈希和本块的 token IDs 计算前缀哈希；未满块时报错。
    std::int64_t get_hash() const;
    bool is_pinned() const noexcept;

private:
    friend class BlockManager;
    void reset() noexcept;

    inline static std::size_t block_size_ = 0; // 每个块能存的 token 数，首个块池建好时设置。
    const BlockId id_;
    std::vector<std::int32_t> token_ids_; // 按写入顺序记录本块已有有效 K/V 的 token。
    std::size_t ref_count_ = 0;
    std::int64_t prefix_block_hash_ = -1; // 前驱块的哈希；-1 表示前驱是逻辑根块。
};

// 按预算创建并持有 K/V 块。
class BlockManager {
public:
    explicit BlockManager(const BlockManagerConfig& config);
    BlockManager(const BlockManager&) = delete;
    BlockManager& operator=(const BlockManager&) = delete;

    std::size_t block_size() const noexcept;
    Device device() const noexcept { return device_; }
    // 借用已认领的 FP32 块。历史整块只读，之后的块必须可写。
    std::vector<float*> block_addresses(const std::vector<BlockId>& block_ids, std::size_t kv_len) const;
    std::size_t num_blocks() const noexcept;
    std::size_t num_free_blocks() const noexcept;
    // 只统计指定块号中没有引用的块；块号不得重复。
    std::size_t num_free_blocks(const std::vector<BlockId>& block_ids) const;
    bool can_allocate(std::size_t needed_blocks) const noexcept;
    // 从池里领出 num_blocks 个块号；空闲块不足时不占用任何块。
    std::optional<std::vector<BlockId>> allocate_block(std::size_t num_blocks);

    // prefix_hits 是不重复的已命中整块。给每块增加一次引用，把原本空闲的块移出队列。
    void pin_block(const std::vector<BlockId>& prefix_hits);

    // 释放 id 的一次引用；引用计数归零时才归还块号。
    void release_block(BlockId id);

    // 发布已写满且仍被请求持有的块；前驱须已发布，首块传 std::nullopt。
    void publish_block(BlockId id, std::optional<BlockId> previous_block_id,
                       const std::vector<std::int32_t>& block_token_ids);

    // block_token_ids 是当前整块的 token；命中时更新 prefix_hash，未命中时保持不变。
    std::optional<BlockId> match_block(std::int64_t& prefix_hash,
                                       const std::vector<std::int32_t>& block_token_ids) const;

private:
    Device device_;
    std::size_t block_stride_bytes_;
    DataPtr storage_;           // 整个 KV 池只分配一次，页起点由块号和字节步长计算。
    std::vector<Block> blocks_; // BlockId 是块在池中的固定下标。
    std::deque<BlockId> free_blocks;
    std::unordered_map<std::int64_t, BlockId> hash_to_id;
};

} // namespace mtensor
