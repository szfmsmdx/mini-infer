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

    // 根据刚查询的前缀命中准备 KV；可用块不足时返回 false，不改变请求。
    bool try_prepare_prefill(Request& req, const std::vector<BlockId>& prefix_hits);

    // 按请求顺序返回连续命中的前缀块号，不增加块的引用计数。
    std::vector<BlockId> get_computed_blocks(const Request& req) const;

    // 新请求确认入场后，认领本次查询命中的块，并把命中 token 计入已计算进度。
    // 查询和认领之间不能覆盖命中块。
    void pin(Request& req, const std::vector<BlockId>& prefix_hits);

    // 为本轮 token 补块，可多留一个位置；容量不足时返回 false，不改变请求或块池。
    bool allocate(Request& req, std::size_t scheduled_tokens, bool reserve_next_token = false);

    // 前向成功并更新计算进度后调用；用本轮开始前的已计算 token 数定位新满块。
    void publish(const Request& req, std::size_t previous_computed_tokens);

    // 调用方确认设备不再访问请求的块后，归还这些块并清空块表。
    void release(Request& req);

private:
    std::size_t blocks_for_tokens(std::size_t token_count) const noexcept;

    BlockManager block_manager_;
};

} // namespace mtensor
