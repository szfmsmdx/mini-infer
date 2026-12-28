#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <picosha2.h>
#include <stdexcept>

#include "inference/block_manager.h"
#include "core/runtime/memory.h"
#include "core/tensor/check.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

// ----------------------------- Block -----------------------------
BlockHash Block::hash(BlockHash prefix_hash, const std::int32_t* tokens) {
    // 用前驱哈希和本块的 token ID 计算前缀哈希。
    picosha2::hash256_one_by_one hash;
    auto write_le = [&hash](auto word) {
        std::array<std::uint8_t, sizeof(word)> bytes;
        for (auto& byte : bytes) {
            byte = static_cast<std::uint8_t>(word);
            word >>= 8;
        }
        hash.process(bytes.begin(), bytes.end());
    };
    // 统一用小端编码：先写 8 字节的前驱哈希，再写每个 4 字节的 token ID。
    write_le(static_cast<std::uint64_t>(prefix_hash));
    for (std::size_t i = 0; i < block_size_; ++i) write_le(static_cast<std::uint32_t>(tokens[i]));
    hash.finish();

    // 取摘要的前 63 位，-1 保留给根。
    std::array<std::uint8_t, 8> digest;
    hash.get_hash_bytes(digest.begin(), digest.end());
    std::uint64_t key = 0;
    for (auto byte : digest) key = (key << 8) | byte;
    return static_cast<std::int64_t>(key >> 1);
}

bool Block::is_pinned() const noexcept {
    return ref_count_ > 0;
}

// ----------------------------- Block Manager -----------------------------
BlockManagerConfig::BlockManagerConfig(const InferenceConfig& inference_config, const ModelConfig& model_config,
                                       std::size_t budget_bytes)
    : block_size(inference_config.cache_config.block_size), budget_bytes(budget_bytes), num_layers(model_config.layers),
      kv_width(model_config.kv_width()), device(inference_config.device),
      kv_cache_dtype(inference_config.cache_config.resolve_kv_cache_dtype(model_config.dtype)) {}

std::size_t BlockManagerConfig::block_stride_bytes() const {
    if (block_size == 0 || num_layers <= 0 || kv_width <= 0) {
        throw std::invalid_argument("Invalid KV block dimensions");
    }
    CheckFloatingDtype(kv_cache_dtype, "Unsupported KV block dtype");
    // 单块按 [层数, K/V, 每块 token 数, KV 宽度] 排列，整块按设备要求对齐。
    std::size_t bytes = 2 * dtype_size(kv_cache_dtype);
    for (std::size_t extent : {block_size, static_cast<std::size_t>(num_layers), static_cast<std::size_t>(kv_width)}) {
        if (bytes > std::numeric_limits<std::size_t>::max() / extent) {
            throw std::overflow_error("KV block byte size exceeds size_t");
        }
        bytes *= extent;
    }
    return AlignBlockSize(device, bytes);
}

BlockManager::BlockManager(const BlockManagerConfig& config)
    : device_(config.device), kv_cache_dtype_(config.kv_cache_dtype), block_stride_bytes_(config.block_stride_bytes()),
      storage_(nullptr, device_, nullptr) {
    if (Block::block_size() != 0 && Block::block_size() != config.block_size) {
        throw std::invalid_argument("All block pools must use the same token capacity");
    }
    const auto count = config.budget_bytes / block_stride_bytes_;
    if (count == 0) throw std::invalid_argument("KV cache budget must cover at least one block");
    blocks_.resize(count);
    for (BlockId id = 0; id < count; ++id) free_blocks.push_back(id);
    storage_ = GetAllocator(device_).allocate(count * block_stride_bytes_);
    if (Block::block_size() == 0) Block::block_size_ = config.block_size;
}

std::size_t BlockManager::block_size() const noexcept {
    return Block::block_size();
}

KVBlockTable BlockManager::block_table(const std::vector<BlockId>& block_ids, std::size_t kv_len) const {
    const auto history_blocks = kv_len / block_size();
    KVBlockTable table{kv_cache_dtype_, {}, device_};
    auto& addresses = table.addresses;
    addresses.reserve(block_ids.size());
    for (const auto id : block_ids) {
        const auto& block = blocks_.at(id);
        if (!block.is_pinned()) throw std::invalid_argument("KV cache block is not pinned");
        // 历史整块只读。其余块可能写入 KV，取址时必须独占且未发布。
        if (addresses.size() >= history_blocks && (block.published_ || block.ref_count_ != 1)) {
            throw std::invalid_argument("Cannot write to a published or shared KV cache block");
        }
        auto* page = static_cast<std::byte*>(storage_.get()) + id * block_stride_bytes_;
        addresses.push_back(page);
    }
    return table;
}

std::size_t BlockManager::num_blocks() const noexcept {
    return blocks_.size();
}

std::size_t BlockManager::num_free_blocks() const noexcept {
    return free_blocks.size();
}

std::size_t BlockManager::num_free_blocks(const std::vector<BlockId>& block_ids) const {
    return std::count_if(block_ids.begin(), block_ids.end(),
                         [this](BlockId id) { return !blocks_.at(id).is_pinned(); });
}

bool BlockManager::can_allocate(std::size_t needed_blocks) const noexcept {
    return needed_blocks <= num_free_blocks();
}

std::optional<std::vector<BlockId>> BlockManager::allocate_block(std::size_t num_blocks) {
    // 从 free_blocks 分配 num_blocks 个物理块，返回块号列表。
    if (!can_allocate(num_blocks)) return std::nullopt;

    std::vector<BlockId> allocated_block_ids;
    allocated_block_ids.reserve(num_blocks);
    while (allocated_block_ids.size() < num_blocks) {
        // CUDA 上复用物理块时，新的读写必须排在此前的访问之后。
        const BlockId id = free_blocks.front();
        Block& block = blocks_[id];
        // 同一前缀可能有多个副本。只移除当前块的映射。
        if (block.published_) {
            const auto [first, last] = hash_to_id.equal_range(block.hash_);
            const auto it = std::find_if(first, last, [id](const auto& entry) { return entry.second == id; });
            if (it == last) throw std::logic_error("Missing published KV block");
            hash_to_id.erase(it);
            block.published_ = false;
        }
        block.hash_ = -1;
        ++block.ref_count_;
        free_blocks.pop_front();
        allocated_block_ids.push_back(id);
    }
    return allocated_block_ids;
}

void BlockManager::pin_block(const std::vector<BlockId>& prefix_hits) {
    // 为 prefix_hits 中的每个块增加一次引用。
    bool has_free_hit = false;
    for (BlockId id : prefix_hits) {
        const Block& block = blocks_.at(id);
        // 同批登记的块已有哈希，但要等前向成功后才会发布。
        if (block.hash_ == -1) {
            throw std::invalid_argument("Expected full KV blocks for the cached prefix");
        }
        if (!block.is_pinned()) has_free_hit = true;
    }
    for (BlockId id : prefix_hits) ++blocks_[id].ref_count_;

    if (!has_free_hit) return;
    // 一次扫描就能从 free_blocks 中移除所有刚被引用的块。
    const auto end = std::remove_if(free_blocks.begin(), free_blocks.end(),
                                    [this](BlockId id) { return blocks_[id].is_pinned(); });
    free_blocks.erase(end, free_blocks.end());
}

void BlockManager::release_block(BlockId id) {
    // 释放一次引用，引用计数归零时将块号放回 free_blocks。
    Block& block = blocks_.at(id);
    if (!block.is_pinned()) {
        throw std::logic_error("Cannot release an unpinned KV block");
    }
    if (block.ref_count_ == 1) {
        // 分配时从队头取块，归还到队尾能让缓存多保留一段时间。
        free_blocks.push_back(id);
        // 已发布的块在重新分配前仍可命中。
        if (!block.published_) block.hash_ = -1;
    }
    --block.ref_count_;
}

void BlockManager::stage_block(BlockId id, BlockHash hash, BatchPrefixes& batch) {
    // 将本轮会写满的块登记到 batch，供同批后续请求复用。
    Block& block = blocks_.at(id);
    if (block.ref_count_ != 1 || block.hash_ != -1 || hash == -1) {
        throw std::logic_error("Only an exclusive KV block can be staged");
    }
    // token 已凑满一块，但 KV 还没写入，暂不加入 hash_to_id。
    block.hash_ = hash;
    // 同一哈希只保留最先登记的块号。
    batch.try_emplace(hash, id);
}

void BlockManager::publish_block(BlockId id, BlockHash hash) {
    // 将已写满的 KV 块发布到 hash_to_id，供后续批次复用。
    Block& block = blocks_.at(id);
    if (!block.is_pinned()) throw std::logic_error("Cannot publish an unpinned KV block");
    if (hash == -1 || (block.hash_ != -1 && block.hash_ != hash)) {
        throw std::logic_error("Cannot change the prefix of a KV block");
    }
    // 同一前缀可以有多个物理副本，每个副本只发布一次。
    if (block.published_) return;
    hash_to_id.emplace(hash, id);
    block.hash_ = hash;
    block.published_ = true;
}

bool BlockManager::is_published(BlockId id, BlockHash hash) const {
    const auto& block = blocks_.at(id);
    return block.published_ && block.hash_ == hash;
}

std::optional<BlockId> BlockManager::match_block(BlockHash hash) const {
    // 按前缀哈希查找已发布的物理块，返回匹配的块号。
    const auto [first, last] = hash_to_id.equal_range(hash);
    if (first == last) return std::nullopt;
    // 优先选仍有引用的副本，避免多占空闲块。
    for (auto it = first; it != last; ++it) {
        if (blocks_[it->second].is_pinned()) return it->second;
    }
    return first->second;
}

} // namespace mtensor
