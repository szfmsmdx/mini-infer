#pragma once

#include <cstddef>
#include <vector>

#include "inference/block_manager.h"

namespace mtensor {

class Request;

// 块表由请求元数据持有，按逻辑位置排列。
class CacheManager {
public:
    explicit CacheManager(const BlockManagerConfig& config);
    const BlockManager& block_manager() const noexcept { return block_manager_; }

    // 查找已发布或本轮前序请求会写满的连续前缀，查询时不占块。
    std::vector<BlockId> match_prefix(Request& req, const BatchPrefixes& batch) const;
    // 复用 prefix_hits，补齐 prefill 所需的块，并向 batch 登记新前缀。
    bool try_prepare_prefill(Request& req, const std::vector<BlockId>& prefix_hits, BatchPrefixes& batch);

    // 为本轮 token 补块，可多留一个位置；容量不足时返回 false，不改变请求或块池。
    bool allocate(Request& req, std::size_t scheduled_tokens, bool reserve_next_token = false);

    // 按入批顺序提交前向结果，更新请求进度并发布新写满的 KV 块。
    void commit(Request& req, std::size_t kv_len, std::size_t count);

    // 调用方确认设备不再访问请求的块后，归还这些块并清空块表。
    void release(Request& req);

private:
    std::size_t blocks_for_tokens(std::size_t token_count) const noexcept;
    const std::vector<BlockHash>& block_hashes(Request& req) const;

    BlockManager block_manager_;
};

} // namespace mtensor
