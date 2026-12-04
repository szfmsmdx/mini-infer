#pragma once

#include <cstddef>
#include <vector>

#include "inference/block_manager.h"

namespace mtensor {

class Request;

// 块表由请求元数据持有，按逻辑位置排列。
class CacheManager {
public:
    explicit CacheManager(BlockManager& block_manager_);

    // 按请求顺序返回连续命中的前缀块号，不增加块的引用计数。
    std::vector<BlockId> get_computed_blocks(const Request& req) const;

    // 已复用的前缀须先计入请求的计算进度和块表。
    // 为该请求本轮排定的 token 准备 KV 空间；块不足时返回 false，不改请求块表。
    bool allocate_slots(Request& req, std::size_t scheduled_tokens);

private:
    BlockManager& block_manager_;
};

} // namespace mtensor
