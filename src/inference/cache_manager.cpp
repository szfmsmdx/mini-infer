#include <stdexcept>

#include "inference/cache_manager.h"
#include "inference/request.h"

namespace mtensor {

CacheManager::CacheManager(const BlockManagerConfig& config)
    : block_manager_(config) {}

std::size_t CacheManager::blocks_for_tokens(std::size_t token_count) const noexcept {
    return token_count == 0 ? 0 : (token_count - 1) / block_manager_.block_size() + 1;
}

const std::vector<BlockHash>& CacheManager::block_hashes(Request& req) const {
    // 补全并返回请求的前缀哈希链 req.block_hashes_。
    const auto block_size = block_manager_.block_size();
    auto& hashes = req.block_hashes_;
    // 只计算新增的整块。token 凑满一块就能算哈希，不必等 KV 写入。
    while (hashes.size() < req.token_ids().size() / block_size) {
        const auto* tokens = req.token_ids().data() + hashes.size() * block_size;
        hashes.push_back(Block::hash(hashes.empty() ? MINI_INFER_ROOT_HASH : hashes.back(), tokens));
    }
    return hashes;
}

std::vector<BlockId> CacheManager::match_prefix(Request& req, const BatchPrefixes& batch) const {
    // 查找请求可复用的最长前缀，按顺序返回命中的物理块号。
    const auto& hashes = block_hashes(req);
    std::vector<BlockId> hits;
    // 最后一个 token 要参与前向，才能得到 logits。
    const auto limit = req.token_ids().empty() ? 0 : (req.token_ids().size() - 1) / block_manager_.block_size();
    for (std::size_t i = 0; i < limit; ++i) {
        // 先查本批，再查已发布的缓存，避免多占空闲块。
        if (const auto it = batch.find(hashes[i]); it != batch.end()) {
            hits.push_back(it->second);
        } else {
            const auto id = block_manager_.match_block(hashes[i]);
            if (!id) break;
            hits.push_back(*id);
        }
    }
    return hits;
}

bool CacheManager::try_prepare_prefill(Request& req, const std::vector<BlockId>& prefix_hits, BatchPrefixes& batch) {
    // 为 prefill 准备块表，并将可共享的新前缀登记到 batch。
    if (req.num_blocks() != 0 || req.num_computed_tokens() != 0) {
        throw std::invalid_argument("Prefill requires an empty request KV cache");
    }
    // 抢占恢复时，已生成的 token 也算在输入长度里。
    const auto prefill_len = req.token_ids().size();
    if (prefill_len == 0 || prefix_hits.size() > (prefill_len - 1) / block_manager_.block_size()) {
        throw std::invalid_argument("Cached prefix must leave at least one token to compute");
    }

    // 采样后还要继续 decode，才需要给新 token 预留 KV。
    const bool reserve_next_token = req.num_generated_tokens() + 1 < req.max_new_token();
    const auto total_blocks = blocks_for_tokens(prefill_len + (reserve_next_token ? 1 : 0));
    const auto new_blocks = total_blocks - prefix_hits.size();
    // pin_block 会占用命中的空闲块，所以 free_hits 也要计入所需容量。
    const auto free_hits = block_manager_.num_free_blocks(prefix_hits);
    if (!block_manager_.can_allocate(new_blocks + free_hits)) return false;

    req.block_ids_.reserve(total_blocks);
    // 先引用 prefix_hits 中的块，避免分配新块时覆盖它们。
    block_manager_.pin_block(prefix_hits);
    req.block_ids_.insert(req.block_ids_.end(), prefix_hits.begin(), prefix_hits.end());
    if (!allocate(req, prefill_len, reserve_next_token)) {
        throw std::logic_error("KV block capacity changed while preparing prefill");
    }

    const auto& hashes = block_hashes(req);
    // 跳过已命中的前缀，只登记本轮会写满的新块。
    for (auto i = prefix_hits.size(); i < hashes.size(); ++i) {
        block_manager_.stage_block(req.block_ids_[i], hashes[i], batch);
    }
    return true;
}

bool CacheManager::allocate(Request& req, std::size_t scheduled_tokens, bool reserve_next_token) {
    // 为请求补齐本轮所需的 KV 块。
    if (scheduled_tokens == 0 && !reserve_next_token) return true;
    if (scheduled_tokens > req.token_ids().size() - req.num_computed_tokens()) {
        throw std::out_of_range("Scheduled token count exceeds the uncomputed token count");
    }

    const auto total_tokens = req.num_computed_tokens() + scheduled_tokens;
    // 下一轮还要 decode 时，可为新采样的 token 预留一个位置。
    const auto total_blocks = blocks_for_tokens(total_tokens + (reserve_next_token ? 1 : 0));
    if (req.num_blocks() >= total_blocks) return true;
    const auto needed_blocks = total_blocks - req.num_blocks();
    if (!block_manager_.can_allocate(needed_blocks)) return false;

    // 先给块表扩容，避免拿到块后存不下块号。
    req.block_ids_.reserve(total_blocks);
    const auto new_blocks = block_manager_.allocate_block(needed_blocks);
    if (!new_blocks) return false;
    req.block_ids_.insert(req.block_ids_.end(), new_blocks->begin(), new_blocks->end());
    return true;
}

void CacheManager::commit(Request& req, std::size_t kv_len, std::size_t count) {
    // 前向成功后，发布本轮新写满的 KV 块并更新请求的计算进度。
    const auto block_size = block_manager_.block_size();
    const auto previous = req.num_computed_tokens();
    // 只有 prefill 能跳过尚未计入进度的前缀，而且只能跳过整块。
    if (kv_len != previous && (previous != 0 || kv_len % block_size != 0)) {
        throw std::invalid_argument("KV length does not match the request progress");
    }
    if (kv_len > req.token_ids().size() || count > req.token_ids().size() - kv_len) {
        throw std::out_of_range("Computed tokens exceed request length");
    }
    const auto total = kv_len + count;
    if (blocks_for_tokens(total) > req.num_blocks()) {
        throw std::logic_error("Computed token count exceeds the request KV block table");
    }

    const auto& hashes = block_hashes(req);
    // 若前缀来自同批请求，写入它的请求必须已提交 KV。
    for (auto i = previous / block_size; i < kv_len / block_size; ++i) {
        if (!block_manager_.is_published(req.block_ids_[i], hashes[i])) {
            throw std::logic_error("Shared prefix must be committed by its writer first");
        }
    }
    for (auto i = kv_len / block_size; i < total / block_size; ++i) {
        block_manager_.publish_block(req.block_ids_[i], hashes[i]);
    }
    req.num_computed_tokens_ = total;
}

void CacheManager::release(Request& req) {
    // 释放请求对 KV 块的引用，清空块表。
    for (BlockId id : req.block_ids_) {
        block_manager_.release_block(id);
    }
    // 被抢占的请求恢复时还要用到 token 和哈希链。
    req.block_ids_.clear();
}

} // namespace mtensor
