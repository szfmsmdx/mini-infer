#include <stdexcept>

#include "inference/cache_manager.h"
#include "inference/request.h"

namespace mtensor {

CacheManager::CacheManager(BlockManager& block_manager)
    : block_manager_(block_manager) {}

std::vector<BlockId> CacheManager::get_computed_blocks(const Request& req) const {
    const auto& token_ids = req.token_ids();
    const std::size_t prompt_len = req.prompt_len();
    const std::size_t block_size = block_manager_.block_size();
    std::int64_t prefix_hash = -1;
    std::vector<BlockId> hits;

    // 只查整块，留最后一个 prompt token 做前向、取 logits。
    const std::size_t num_blocks = prompt_len == 0 ? 0 : (prompt_len - 1) / block_size;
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

bool CacheManager::allocate_slots(Request& req, std::size_t scheduled_tokens) {
    if (scheduled_tokens == 0) return true;
    if (scheduled_tokens > req.token_ids().size() - req.num_computed_tokens()) {
        throw std::out_of_range("Scheduled token count exceeds the uncomputed token count");
    }

    const std::size_t total_tokens = req.num_computed_tokens() + scheduled_tokens;
    // 最后一个 token 的逻辑块下标加 1，就是本轮结束时所需的总块数。
    const std::size_t total_blocks = (total_tokens - 1) / block_manager_.block_size() + 1;

    // 即使池里没有空闲块，请求仍可写入自己尾块的空位。
    if (req.num_blocks() >= total_blocks) return true;
    const std::size_t needed_blocks = total_blocks - req.num_blocks();
    if (!block_manager_.can_allocate(needed_blocks)) return false;

    // 先留好块表空间，避免已经领到块却无法追加块号。
    req.block_ids_.reserve(total_blocks);
    const auto allocated_block_ids = block_manager_.allocate(needed_blocks);
    if (!allocated_block_ids) return false;
    req.block_ids_.insert(req.block_ids_.end(), allocated_block_ids->begin(), allocated_block_ids->end());
    return true;
}

} // namespace mtensor
