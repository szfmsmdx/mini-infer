#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "inference/cache_manager.h"
#include "inference/request.h"
#include "mini_infer/config/inference_config/scheduler_config.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/inference/model_output.h"
#include "core/profiler/metrics.h"

namespace mtensor {

class Scheduler {
public:
    Scheduler(const SchedulerConfig& scheduler_config, const BlockManagerConfig& block_manager_config,
              profile::Metrics* metrics = nullptr);

    // 提交 prompt 时按 KV 总容量限制生成长度，然后创建请求并入队。
    RequestResult add_request(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 在调度轮次之间取消请求并归还其 KV 块；请求不在队列时无操作。
    std::optional<RequestResult> cancel(RequestId req_id);
    std::vector<RequestResult> cancel(const std::vector<RequestId>& req_ids);
    bool has_unfinished_requests() const;

    // 选定本轮请求和输入 token，并准备 KV 块；不把本轮待算的 token 计入计算进度。
    // results 每轮清空后记录抢占和失败；CUDA 上复用块的读写须排在此前的访问之后。
    ModelInput schedule(std::vector<RequestResult>& results);
    // 将执行结果追加到本轮的调度结果中。
    void update_from_output(const ModelInput& input, const ModelOutput& output, std::vector<RequestResult>& results);

private:
    RequestResult cancel_request(Request& request);
    RequestResult preempt();
    void publish_metrics() const;

    profile::SchedulerMetrics metrics_;
    SchedulerConfig config_;
    std::optional<CacheManager> cache_manager_;
    std::deque<Request> waiting_queue_; // 等待首次处理或恢复的请求。
    std::deque<Request> running_queue_; // 持有 KV、尚未结束的请求。
};

} // namespace mtensor
