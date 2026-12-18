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

std::vector<BlockId> CacheManager::match_prefix(Request& req, const BatchPrefixes& batch_prefixes) const {
    const auto block_size = block_manager_.block_size();
    // 尾块还没写满时，先在原块上续写。
    if (req.num_computed_tokens() % block_size != 0) return {};
    const auto& hashes = block_hashes(req);
    std::vector<BlockId> hits;
    // 最后一个 token 要参与前向，才能得到 logits。
    const auto limit = req.token_ids().empty() ? 0 : (req.token_ids().size() - 1) / block_size;
    for (auto i = req.num_computed_tokens() / block_size; i < limit; ++i) {
        // 先查本批，再查已发布的缓存，避免多占空闲块。
        if (const auto it = batch_prefixes.find(hashes[i]); it != batch_prefixes.end()) {
            hits.push_back(it->second);
        } else {
            const auto id = block_manager_.match_block(hashes[i]);
            if (!id) break;
            hits.push_back(*id);
        }
    }
    return hits;
}

bool CacheManager::try_prepare_prefill(Request& req, const std::vector<BlockId>& prefix_hits,
                                       std::size_t scheduled_tokens, BatchPrefixes& batch_prefixes) {
    const auto block_size = block_manager_.block_size();
    const auto hit_tokens = prefix_hits.size() * block_size;
    const auto chunk_start = req.num_computed_tokens() + hit_tokens;
    const auto chunk_end = chunk_start + scheduled_tokens;
    if (scheduled_tokens == 0 || chunk_end > req.token_ids().size()) {
        throw std::invalid_argument("Invalid prefill token range");
    }

    // 只在最后一个 chunk 为后续 decode 预留位置。
    const bool reserve_next_token = chunk_end == req.token_ids().size() && req.num_generated_tokens() + 1 < req.max_new_token();
    if (!prefix_hits.empty()) {
        const auto total_blocks = blocks_for_tokens(chunk_end + (reserve_next_token ? 1 : 0));
        const auto new_blocks = total_blocks - req.num_blocks() - prefix_hits.size();
        // 命中的空闲块也会占用容量，确认够用再 pin。
        if (!block_manager_.can_allocate(new_blocks + block_manager_.num_free_blocks(prefix_hits))) return false;

        req.block_ids_.reserve(total_blocks);
        block_manager_.pin_block(prefix_hits);
        req.block_ids_.insert(req.block_ids_.end(), prefix_hits.begin(), prefix_hits.end());
    }
    if (!allocate(req, hit_tokens + scheduled_tokens, reserve_next_token)) return false;

    const auto& hashes = block_hashes(req);
    // 只登记本轮写满的块，包括上个 chunk 留下的半块。
    for (auto i = chunk_start / block_size; i < chunk_end / block_size; ++i) {
        block_manager_.stage_block(req.block_ids_[i], hashes[i], batch_prefixes);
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
    // 两个 chunk 之间也可能命中新前缀。只能从块边界开始跳过整块。
    if (kv_len < previous || (kv_len != previous && (previous % block_size != 0 || kv_len % block_size != 0))) {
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
