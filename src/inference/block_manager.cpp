#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <picosha2.h>
#include <stdexcept>

#include "inference/block_manager.h"
#include "core/runtime/memory.h"
#include "mini_infer/config/inference_config/inference_config.h"

namespace mtensor {
namespace {

std::size_t BlockBytes(std::size_t block_size, int num_layers, int kv_width, Dtype dtype) {
    const std::size_t element_bytes = dtype_size(dtype);
    if (block_size == 0 || num_layers <= 0 || kv_width <= 0 || element_bytes == 0) {
        throw std::invalid_argument("Invalid KV block dimensions or dtype");
    }

    std::size_t bytes = 2 * element_bytes; // 每个位置同时存 K 和 V。
    for (std::size_t extent : {block_size, static_cast<std::size_t>(num_layers), static_cast<std::size_t>(kv_width)}) {
        if (bytes > std::numeric_limits<std::size_t>::max() / extent) {
            throw std::overflow_error("KV block byte size exceeds size_t");
        }
        bytes *= extent;
    }
    return bytes;
}

std::int64_t HashBlock(std::int64_t prefix_hash, const std::vector<std::int32_t>& block_token_ids) {
    // 固定小端编码：先写 8 字节前驱哈希，再按顺序写每个 4 字节 token ID。
    picosha2::hash256_one_by_one hash;
    auto write_le = [&hash](auto word) {
        std::array<std::uint8_t, sizeof(word)> bytes;
        for (auto& byte : bytes) {
            byte = static_cast<std::uint8_t>(word);
            word >>= 8;
        }
        hash.process(bytes.begin(), bytes.end());
    };
    write_le(static_cast<std::uint64_t>(prefix_hash));
    for (auto id : block_token_ids) write_le(static_cast<std::uint32_t>(id));
    hash.finish();

    // 沿用前驱字段的 int64_t 类型：取摘要的前 63 位，-1 始终保留给根。
    std::array<std::uint8_t, 8> digest;
    hash.get_hash_bytes(digest.begin(), digest.end());
    std::uint64_t key = 0;
    for (auto byte : digest) key = (key << 8) | byte;
    return static_cast<std::int64_t>(key >> 1);
}

} // namespace

// ----------------------------- Block -----------------------------
std::int64_t Block::get_hash() const {
    if (!is_full()) throw std::logic_error("Cannot hash a block before it is full");
    return HashBlock(prefix_block_hash_, token_ids_);
}

bool Block::is_pinned() const noexcept {
    return ref_count_ > 0;
}

void Block::reset() noexcept {
    token_ids_.clear();
    prefix_block_hash_ = -1;
}

// ----------------------------- Block Manager -----------------------------
BlockManager::BlockManager(const BlockManagerConfig& config)
    : BlockManager(config.budget_bytes, config.block_size, config.num_layers, config.kv_width,
                   Dtype::kFloat32, config.device) {}

BlockManager::BlockManager(std::size_t budget_bytes, std::size_t block_size, int num_layers, int kv_width,
                           Dtype dtype, Device device)
    : dtype_(dtype), device_(device),
      block_stride_bytes_(AlignBlockSize(device, BlockBytes(block_size, num_layers, kv_width, dtype))),
      storage_(nullptr, device, nullptr) {
    if (Block::block_size() != 0 && Block::block_size() != block_size) {
        throw std::invalid_argument("All block pools must use the same token capacity");
    }
    const auto count = budget_bytes / block_stride_bytes_;
    if (count == 0) throw std::invalid_argument("KV cache budget must cover at least one block");
    blocks_.reserve(count);
    for (BlockId id = 0; id < count; ++id) {
        blocks_.emplace_back(id);
        free_blocks.push_back(id);
    }
    storage_ = GetAllocator(device).allocate(count * block_stride_bytes_);
    if (Block::block_size() == 0) Block::block_size_ = block_size;
}

std::size_t BlockManager::block_size() const noexcept {
    return Block::block_size();
}

std::vector<float*> BlockManager::block_addresses(const std::vector<BlockId>& block_ids,
                                                  std::size_t kv_len) const {
    if (dtype_ != Dtype::kFloat32) throw std::invalid_argument("Paged attention requires FP32 KV blocks");
    const auto history_blocks = kv_len / block_size();
    std::vector<float*> addresses;
    addresses.reserve(block_ids.size());
    for (const auto id : block_ids) {
        const auto& block = blocks_.at(id);
        if (!block.is_pinned()) throw std::invalid_argument("KV cache block is not pinned");
        if (addresses.size() >= history_blocks && (block.is_full() || block.ref_count_ != 1)) {
            throw std::invalid_argument("Cannot write to a published or shared KV cache block");
        }
        auto* page = static_cast<std::byte*>(storage_.get()) + id * block_stride_bytes_;
        addresses.push_back(reinterpret_cast<float*>(page));
    }
    return addresses;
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
    // 只从已建好的池中领取块号并登记占用，不重新分配或写入 K/V 存储。
    if (!can_allocate(num_blocks)) return std::nullopt;

    std::vector<BlockId> allocated_block_ids;
    allocated_block_ids.reserve(num_blocks);
    while (allocated_block_ids.size() < num_blocks) {
        const BlockId id = free_blocks.front();
        Block& block = blocks_[id];
        // 相同前缀可能有多个物理副本，只删指向当前块号的映射。
        if (!hash_to_id.empty() && block.is_full()) {
            const auto cached = hash_to_id.find(block.get_hash());
            if (cached != hash_to_id.end() && cached->second == id) {
                hash_to_id.erase(cached);
            }
        }
        block.reset();
        ++block.ref_count_;
        free_blocks.pop_front();
        allocated_block_ids.push_back(id);
    }
    return allocated_block_ids;
}

void BlockManager::pin_block(const std::vector<BlockId>& prefix_hits) {
    // 保住请求命中的前缀 KV，不领新块，也不改前缀索引。
    bool has_free_hit = false;
    for (BlockId id : prefix_hits) {
        const Block& block = blocks_.at(id);
        if (!block.is_full()) {
            throw std::invalid_argument("Expected full KV blocks for the cached prefix");
        }
        if (!block.is_pinned()) has_free_hit = true;
    }
    for (BlockId id : prefix_hits) ++blocks_[id].ref_count_;

    if (!has_free_hit) return;
    // 空闲队列原本只含零引用的块；扫一次就能移走刚加了引用的块。
    const auto end = std::remove_if(free_blocks.begin(), free_blocks.end(),
                                    [this](BlockId id) { return blocks_[id].is_pinned(); });
    free_blocks.erase(end, free_blocks.end());
}

void BlockManager::release_block(BlockId id) {
    Block& block = blocks_.at(id);
    if (!block.is_pinned()) {
        throw std::logic_error("Cannot release an unpinned KV block");
    }
    if (block.ref_count_ == 1) {
        // allocate_block 从队头取块；放到队尾能让刚归还块里的前缀缓存保留更久。
        free_blocks.push_back(id);
    }
    --block.ref_count_;
}

void BlockManager::publish_block(BlockId id, std::optional<BlockId> previous_block_id,
                                 const std::vector<std::int32_t>& block_token_ids) {
    if (block_token_ids.size() != block_size()) {
        throw std::invalid_argument("Expected one full block of token IDs");
    }
    Block& block = blocks_.at(id);
    if (!block.is_pinned()) {
        throw std::logic_error("Cannot publish an unpinned KV block");
    }

    const std::int64_t prefix_hash = previous_block_id ? blocks_.at(*previous_block_id).get_hash() : -1;
    if (!block.is_full()) {
        block.token_ids_ = block_token_ids;
        block.prefix_block_hash_ = prefix_hash;
    } else if (block.prefix_block_hash_ != prefix_hash || block.token_ids_ != block_token_ids) {
        throw std::logic_error("Cannot change the prefix of a published KV block");
    }

    // 同一前缀可能已有其他物理副本；保留现有映射。
    hash_to_id.try_emplace(block.get_hash(), id);
}

std::optional<BlockId> BlockManager::match_block(std::int64_t& prefix_hash,
                                                 const std::vector<std::int32_t>& block_token_ids) const {
    if (block_token_ids.size() != block_size()) throw std::invalid_argument("Expected one full block of token IDs");
    const auto block_hash = HashBlock(prefix_hash, block_token_ids);
    const auto it = hash_to_id.find(block_hash);
    if (it == hash_to_id.end()) return std::nullopt;

    prefix_hash = block_hash;
    return it->second;
}

} // namespace mtensor
