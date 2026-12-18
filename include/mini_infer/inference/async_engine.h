#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "mini_infer/inference/engine.h"

namespace mtensor {

// 一个请求对应一个消费者。推理线程只追加增量，消费者在锁外处理取出的结果。
class Response {
public:
    // 取走尚未消费的全部结果，超时返回 false。读到终态后停止等待。
    bool wait_for(std::vector<RequestResult>& results, std::chrono::milliseconds timeout);

private:
    friend class AsyncEngine;
    void publish(RequestResult result);

    std::mutex mutex_;
    std::condition_variable ready_;
    std::vector<RequestResult> results_;
    std::atomic<bool> cancel_requested_{false};
    std::optional<RequestId> req_id_; // 仅推理线程读写，提交成功后赋值。
};

class AsyncEngine {
public:
    // 仅借用计数器；调用方须等推理线程退出后再销毁它。
    AsyncEngine(const InferenceConfig& inference_config, const ModelConfig& model_config,
                profile::Metrics* metrics = nullptr);
    ~AsyncEngine();

    // 入队后立即返回。Engine 接受时首条结果为 kWaiting，拒绝时为 kError。
    std::shared_ptr<Response> submit(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 允许在 Engine 分配请求 ID 之前取消。已结束的请求保持原终态。
    void cancel(const std::shared_ptr<Response>& response);
    // 停服或推理线程异常退出后不再接受请求。
    bool is_running() const;
    // 停止接收新请求，通知推理线程在轮次之间取消未完成的请求。
    void stop();

private:
    struct PendingRequest {
        std::vector<std::int32_t> prompt;
        std::size_t max_new_token;
        std::shared_ptr<Response> response;
    };

    void run(profile::Metrics* metrics);

    Engine engine_;
    mutable std::mutex mutex_;
    std::condition_variable work_;
    bool stopping_ = false;
    std::vector<PendingRequest> pending_;
    std::vector<std::shared_ptr<Response>> cancellations_;
    std::thread thread_;
};

} // namespace mtensor
