#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

#include "inference/cache_manager.h"
#include "inference/request.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/inference/model_output.h"

namespace mtensor {

class Scheduler {
public:
    // Scheduler 自己管理请求用块；借用的块池须比 Scheduler 活得更久。
    explicit Scheduler(BlockManager& blocks, std::size_t max_batch_size = 1,
                       std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max());

    // 提交 prompt 时按 KV 总容量限制生成长度，然后创建请求并入队。
    RequestId add_request(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 已构造的请求按给定的生成预算入队；入队不分配 KV 块。
    RequestId add_request(Request request);
    // 在调度轮次之间取消请求并归还其 KV 块；请求不在队列时无操作。
    void cancel(RequestId req_id);
    bool has_unfinished_requests() const;

    // 选定本轮请求和输入 token，并准备 KV 块；不把本轮待算的 token 计入计算进度。
    // 申请缺块时可能抢占请求。CUDA 上复用块的读写须排在此前的访问之后。
    ModelInput schedule();
    // 提交成功执行的一轮。
    void update_from_output(const ModelInput& input, const ModelOutput& output);
    // 抢占非空 running 队列的队尾，KV 块的复用遵循同一执行顺序。
    void preempt();

private:
    CacheManager cache_manager_;
    std::size_t max_batch_size_;
    std::size_t max_batched_tokens_;
    std::deque<Request> waiting_queue_; // 等待首次处理或恢复的请求。
    std::deque<Request> running_queue_; // 持有 KV、尚未结束的请求。
};

} // namespace mtensor
