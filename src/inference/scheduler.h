#pragma once

#include <cstddef>
#include <deque>

#include "inference/request.h"
#include "mini_infer/inference/model_input.h"

namespace mtensor {

class CacheManager;
struct StepResult;

struct Events {};

class Scheduler {
public:
    explicit Scheduler(CacheManager& cache_manager, std::size_t batch_size = 1);

    // 将新请求放入等待队列，不分配 KV 块。
    void add_request(Request request);
    bool has_unfinished_requests() const;

    // 选定本轮请求和输入 token，并准备 KV 块；不把本轮待算的 token 计入计算进度。
    ModelInput schedule();
    Events update_from_output(const ModelInput& input, const StepResult& output);

private:
    CacheManager& cache_manager_;
    std::size_t max_batch_size_;
    std::deque<Request> waiting_queue_; // 已登记、尚未安排首轮的请求。
    std::deque<Request> running_queue_; // 已安排首轮、尚未结束的请求。
};

} // namespace mtensor
