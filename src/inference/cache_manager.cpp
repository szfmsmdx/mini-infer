#include <optional>
#include <stdexcept>

#include "inference/cache_manager.h"
#include "inference/request.h"

namespace mtensor {

CacheManager::CacheManager(BlockManager& block_manager)
    : block_manager_(block_manager) {}

std::size_t CacheManager::blocks_for_tokens(std::size_t token_count) const noexcept {
    // 最后一个 token 的逻辑块下标加 1，就是本轮结束时所需的总块数。
    return token_count == 0 ? 0 : (token_count - 1) / block_manager_.block_size() + 1;
}

bool CacheManager::try_prepare_prefill(Request& req) {
    // 可能有被 preempt 的情况，所以 prefill len != prompt_len
    const auto prefill_len = req.token_ids().size();
    const auto generated = prefill_len - req.prompt_len();
    // 只有采样后还要继续 decode 时，才为这个新 token 预留 KV。
    const bool reserve_next_token = generated + 1 < req.max_new_token();
    const auto total_blocks = blocks_for_tokens(prefill_len + (reserve_next_token ? 1 : 0));
    if (total_blocks > block_manager_.num_blocks()) throw std::length_error("Prefill exceeds KV cache capacity");

    const auto prefix_hits = get_computed_blocks(req);
    const auto new_blocks = total_blocks - prefix_hits.size();
    const auto free_hits = block_manager_.num_free_blocks(prefix_hits);
    if (!block_manager_.can_allocate(new_blocks + free_hits)) return false;

    pin(req, prefix_hits);
    if (!allocate(req, prefill_len - req.num_computed_tokens(), reserve_next_token)) {
        throw std::logic_error("KV block capacity changed while preparing prefill");
    }
    return true;
}

std::vector<BlockId> CacheManager::get_computed_blocks(const Request& req) const {
    const auto& token_ids = req.token_ids();
    const std::size_t block_size = block_manager_.block_size();
    std::int64_t prefix_hash = -1;
    std::vector<BlockId> hits;

    // 只查整块，留最后一个已知 token 做前向、取 logits。
    const auto num_blocks = token_ids.empty() ? 0 : (token_ids.size() - 1) / block_size;
    std::vector<std::int32_t> block_token_ids;
    for (std::size_t i = 0; i < num_blocks; ++i) {
        const auto first = token_ids.begin() + i * block_size;
        block_token_ids.assign(first, first + block_size);
        const auto id = block_manager_.match_block(prefix_hash, block_token_ids);
        if (!id) break;
        hits.push_back(*id);
    }
    return hits;
}

void CacheManager::pin(Request& req, const std::vector<BlockId>& prefix_hits) {
    // 只接入已经算好的前缀 KV，新写入所需的块由 allocate() 另行分配。
    if (prefix_hits.empty()) return;
    if (req.num_blocks() != 0 || req.num_computed_tokens() != 0) {
        throw std::invalid_argument("Prefix hits require an empty request KV cache");
    }

    const auto block_size = block_manager_.block_size();
    const auto prefill_len = req.token_ids().size();
    if (prefill_len == 0 || prefix_hits.size() > (prefill_len - 1) / block_size) {
        throw std::invalid_argument("Cached prefix must leave at least one token to compute");
    }

    req.block_ids_.reserve(prefix_hits.size());
    block_manager_.pin_block(prefix_hits);
    req.block_ids_.insert(req.block_ids_.end(), prefix_hits.begin(), prefix_hits.end());
    req.mark_tokens_computed(prefix_hits.size() * block_size);
}

bool CacheManager::allocate(Request& req, std::size_t scheduled_tokens, bool reserve_next_token) {
    if (scheduled_tokens == 0 && !reserve_next_token) return true;
    if (scheduled_tokens > req.token_ids().size() - req.num_computed_tokens()) {
        throw std::out_of_range("Scheduled token count exceeds the uncomputed token count");
    }

    const auto total_tokens = req.num_computed_tokens() + scheduled_tokens;
    const auto total_blocks = blocks_for_tokens(total_tokens + (reserve_next_token ? 1 : 0));
    // 即使池里没有空闲块，请求仍可写入自己尾块的空位。
    if (req.num_blocks() >= total_blocks) return true;
    const auto needed_blocks = total_blocks - req.num_blocks();
    if (!block_manager_.can_allocate(needed_blocks)) return false;

    // 先留好块表空间，避免已经领到块却无法追加块号。
    req.block_ids_.reserve(total_blocks);
    const auto new_blocks = block_manager_.allocate_block(needed_blocks);
    if (!new_blocks) return false;
    req.block_ids_.insert(req.block_ids_.end(), new_blocks->begin(), new_blocks->end());
    return true;
}

void CacheManager::publish(const Request& req, std::size_t previous_computed_tokens) {
    const auto computed_tokens = req.num_computed_tokens();
    if (previous_computed_tokens > computed_tokens) {
        throw std::out_of_range("Previous computed token count exceeds current progress");
    }

    // 只发布两个计算进度之间新写满的块，不发布已分配的尾部半块。
    const auto block_size = block_manager_.block_size();
    const auto begin = previous_computed_tokens / block_size;
    const auto end = computed_tokens / block_size;
    if (end > req.num_blocks()) {
        throw std::logic_error("Computed token count exceeds the request KV block table");
    }

    const auto& token_ids = req.token_ids();
    std::vector<std::int32_t> block_token_ids;
    for (auto i = begin; i < end; ++i) {
        const auto first = token_ids.begin() + i * block_size;
        block_token_ids.assign(first, first + block_size);

        std::optional<BlockId> previous_block_id;
        if (i != 0) {
            previous_block_id = req.block_ids_[i - 1];
        }
        block_manager_.publish_block(req.block_ids_[i], previous_block_id, block_token_ids);
    }
}

void CacheManager::release(Request& req) {
    for (BlockId id : req.block_ids_) {
        block_manager_.release_block(id);
    }
    req.block_ids_.clear();
}

} // namespace mtensor
