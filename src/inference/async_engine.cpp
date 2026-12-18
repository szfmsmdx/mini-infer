#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "mini_infer/inference/async_engine.h"
#include "core/profiler/metrics.h"
#include "core/profiler/profiler.h"

namespace mtensor {

bool Response::wait_for(std::vector<RequestResult>& results, std::chrono::milliseconds timeout) {
    results.clear();
    std::unique_lock<std::mutex> lock(mutex_);
    if (!ready_.wait_for(lock, timeout, [&] { return !results_.empty(); })) return false;
    results.swap(results_);
    return true;
}

void Response::publish(RequestResult result) {
    std::unique_lock<std::mutex> lock(mutex_);
    // 消费者一次取走全部未读结果，只有缓冲区从空变为非空时才需要唤醒它。
    const bool wake = results_.empty();
    results_.push_back(std::move(result));
    lock.unlock();
    if (wake) ready_.notify_one();
}

AsyncEngine::AsyncEngine(const InferenceConfig& inference_config, const ModelConfig& model_config,
                         profile::Metrics* metrics)
    : engine_(inference_config, model_config, metrics), thread_(&AsyncEngine::run, this, metrics) {}

AsyncEngine::~AsyncEngine() {
    stop();
    thread_.join();
}

std::shared_ptr<Response> AsyncEngine::submit(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    profile::Scope enqueue(profile::Tag::Enqueue);
    auto response = std::make_shared<Response>();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) throw std::runtime_error("AsyncEngine is stopped");
        pending_.push_back({std::move(prompt), max_new_token, response});
    }
    work_.notify_one();
    return response;
}

void AsyncEngine::cancel(const std::shared_ptr<Response>& response) {
    // exchange 返回旧值，只有首次将标记从 false 改为 true 的线程才会提交取消请求。
    if (!response || response->cancel_requested_.exchange(true)) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) return;
        cancellations_.push_back(response);
    }
    work_.notify_one();
}

bool AsyncEngine::is_running() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !stopping_;
}

void AsyncEngine::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    work_.notify_one();
}

void AsyncEngine::run([[maybe_unused]] profile::Metrics* metrics) {
    std::unordered_map<RequestId, std::shared_ptr<Response>> responses;
    // 按 req_id 将推理和批量取消的结果分发给对应的 Response，发出终态后移除映射。
    const auto dispatch = [&responses](std::vector<RequestResult> results) {
        profile::Scope dispatch_results(profile::Tag::Dispatch);
        for (auto& result : results) {
            const auto id = result.req_id.value();
            const bool finished = result.is_finished();
            responses.at(id)->publish(std::move(result));
            if (finished) responses.erase(id);
        }
    };
    std::vector<PendingRequest> pending;
    std::vector<std::shared_ptr<Response>> cancellations;
    std::vector<RequestId> cancel_ids;
    RequestStatus status = RequestStatus::kCancelled;
    std::string failure;
    try {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                while (!stopping_ && pending_.empty() && cancellations_.empty() && !engine_.has_unfinished_requests()) {
                    profile::Scope wait(profile::Tag::WaitRequests);
                    work_.wait(lock);
                }
                if (stopping_) break;
                // 锁内只交换队列，锁外处理本轮请求。推理期间 HTTP 线程仍可入队。
                pending.swap(pending_);
                cancellations.swap(cancellations_);
            }

            // 未提交的请求在下面直接跳过。已结束的请求不再发出第二个终态。
            for (const auto& response : cancellations) {
                const auto id = response->req_id_;
                if (id && responses.count(*id)) cancel_ids.push_back(*id);
            }
            cancellations.clear();
            if (!cancel_ids.empty()) {
                dispatch(engine_.cancel(cancel_ids));
                cancel_ids.clear();
            }

            for (auto& request : pending) {
                auto& response = request.response;
                auto result = response->cancel_requested_
                                  ? RequestResult{std::nullopt, RequestStatus::kCancelled, std::nullopt, {}}
                                  : engine_.submit(std::move(request.prompt), request.max_new_token);
                if (result.req_id) {
                    response->req_id_ = result.req_id;
                    responses.emplace(*result.req_id, response);
                }
#ifdef ENABLE_SERVER_STATS
                if (metrics && !result.req_id) metrics->not_admitted(result.status);
#endif
                response->publish(std::move(result));
                // 清掉 pending 中已处理的引用，避免后续请求抛异常时在清理阶段重复回传终态。
                response.reset();
            }
            pending.clear();

            if (engine_.has_unfinished_requests()) dispatch(engine_.step());
        }

        // 正常停服时，一次取消所有已提交但尚未结束的请求。
        for (const auto& entry : responses) cancel_ids.push_back(entry.first);
        dispatch(engine_.cancel(cancel_ids));
    } catch (const std::exception& error) {
        // 前向失败后 KV 可能只写入了一部分，停止使用这个 Engine。
        status = RequestStatus::kError;
        failure = error.what();
        stop();
    }

    // 停止接收请求后，先发布引擎终态，再唤醒仍在等待结果的消费者。
#ifdef ENABLE_SERVER_STATS
    if (metrics) metrics->stopped(status == RequestStatus::kError, pending_.size());
#endif
    for (auto& [id, response] : responses) {
        response->publish({id, status, std::nullopt, failure});
    }
    for (const auto& request : pending) {
        if (request.response) request.response->publish({std::nullopt, status, std::nullopt, failure});
    }
    for (const auto& request : pending_) {
        request.response->publish({std::nullopt, status, std::nullopt, failure});
    }
    pending_.clear();
    cancellations_.clear();
}

} // namespace mtensor
