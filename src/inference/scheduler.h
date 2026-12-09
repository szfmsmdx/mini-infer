#pragma once

#include <cstddef>
#include <deque>

#include "inference/cache_manager.h"
#include "inference/request.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/inference/model_output.h"

namespace mtensor {

class Scheduler {
public:
    // Scheduler 自己管理请求用块；借用的块池须比 Scheduler 活得更久。
    explicit Scheduler(BlockManager& blocks, std::size_t max_batch_size = 1);

    // 将新请求放入等待队列，不分配 KV 块。
    void add_request(Request request);
    bool has_unfinished_requests() const;

    // 选定本轮请求和输入 token，并准备 KV 块；不把本轮待算的 token 计入计算进度。
    // 申请缺块时可能抢占请求，调用前 Worker 须完成上一轮对 KV 块的访问。
    ModelInput schedule();
    // 提交成功执行的一轮。调用前，Worker 须完成本轮对 KV 块的访问。
    void update_from_output(const ModelInput& input, const ModelOutput& output);
    // 抢占 running 队尾；调用时队列须非空，且 Worker 已用完该请求的 KV 块。
    void preempt();

private:
    CacheManager cache_manager_;
    std::size_t max_batch_size_;
    std::deque<Request> waiting_queue_; // 等待首次处理或恢复的请求。
    std::deque<Request> running_queue_; // 持有 KV、尚未结束的请求。
};

} // namespace mtensor
