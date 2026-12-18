#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "inference/scheduler.h"
#include "inference/block_manager.h"
#include "inference/request.h"
#include "utils/logger.h"

namespace mtensor {

namespace {

void AddToBatch(std::vector<ModelInputItem>& batches, const Request& request, const BlockManager& block_manager,
                std::size_t end_pos, bool is_decode) {
    const auto kv_len = request.num_computed_tokens();
    const auto scheduled_tokens = end_pos - kv_len;
    const bool need_sample = request.num_generated_tokens() < request.max_new_token();
    batches.emplace_back(request.next_input_tokens(scheduled_tokens, block_manager.device()), kv_len,
                         block_manager.block_addresses(request.block_ids(), kv_len), is_decode,
                         request.req_id(), need_sample);
}

} // namespace

void Scheduler::publish_metrics() const {
    metrics_.publish(waiting_queue_.size(), running_queue_.size(), cache_manager_->block_manager());
}

Scheduler::Scheduler(const SchedulerConfig& scheduler_config, const BlockManagerConfig& block_manager_config,
                     profile::Metrics* metrics)
    : metrics_(metrics), config_(scheduler_config) {
    config_.validate();
    cache_manager_.emplace(block_manager_config);
    publish_metrics();
    if (logger.has_server_output()) {
        const auto& blocks = cache_manager_->block_manager();
        logger.progress("KV cache | " + std::to_string(blocks.num_blocks()) + " blocks x " +
                        std::to_string(blocks.block_size()) + " tokens = " +
                        std::to_string(blocks.num_blocks() * blocks.block_size()) + " tokens");
    }
}

RequestResult Scheduler::add_request(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    if (prompt.empty()) return RequestResult::error("Prompt is empty");
    const auto& blocks = cache_manager_->block_manager();
    const auto capacity = blocks.num_blocks() * blocks.block_size();
    if (prompt.size() > capacity) return RequestResult::error("Prompt exceeds KV cache capacity");
    // 最后一个生成的 token 直接返回，无需为它写 KV。
    const auto limit = std::min(max_new_token, capacity - prompt.size() + 1);
    auto& request = waiting_queue_.emplace_back(std::move(prompt), limit);
#ifdef ENABLE_METRICS
    request.last_token_time_ = metrics_.now();
#endif
    publish_metrics();
    return {request.req_id(), request.status_, std::nullopt, {}};
}

RequestResult Scheduler::cancel_request(Request& request) {
    request.status_ = RequestStatus::kCancelled;
    cache_manager_->release(request);
    metrics_.cancelled();
    return {request.req_id(), request.status_, std::nullopt, {}};
}

std::optional<RequestResult> Scheduler::cancel(RequestId req_id) {
    for (auto* queue : {&running_queue_, &waiting_queue_}) {
        const auto it = std::find_if(queue->begin(), queue->end(),
                                     [req_id](const Request& req) { return req.req_id() == req_id; });
        if (it == queue->end()) continue;
        auto result = cancel_request(*it);
        queue->erase(it);
        publish_metrics();
        return result;
    }
    return std::nullopt;
}

std::vector<RequestResult> Scheduler::cancel(const std::vector<RequestId>& req_ids) {
    std::vector<RequestResult> results;
    if (req_ids.empty()) return results;
    if (req_ids.size() == 1) {
        if (auto result = cancel(req_ids.front())) results.push_back(std::move(*result));
        return results;
    }

    const std::unordered_set<RequestId> ids(req_ids.begin(), req_ids.end());
    results.reserve(ids.size());
    for (auto* queue : {&running_queue_, &waiting_queue_}) {
        // 保留原有调度顺序，扫描结束后一次截掉队尾，避免反复从 deque 中间删除。
        auto write = queue->begin();
        for (auto it = queue->begin(); it != queue->end(); ++it) {
            if (ids.count(it->req_id())) {
                results.push_back(cancel_request(*it));
                continue;
            }
            if (write != it) *write = std::move(*it);
            ++write;
        }
        queue->erase(write, queue->end());
        if (results.size() == ids.size()) break;
    }
    publish_metrics();
    return results;
}

bool Scheduler::has_unfinished_requests() const {
    return !waiting_queue_.empty() || !running_queue_.empty();
}

RequestResult Scheduler::preempt() {
    // preempt 尚未入队的 running queue 队尾请求
    auto& request = waiting_queue_.emplace_front(std::move(running_queue_.back()));
    running_queue_.pop_back();
    cache_manager_->release(request);
    request.reset_computed_tokens();
    request.status_ = RequestStatus::kWaiting;
    return {request.req_id(), request.status_, std::nullopt, {}};
}

ModelInput Scheduler::schedule(std::vector<RequestResult>& results) {
    const auto start = metrics_.now();
    results.clear();
    const auto& block_manager = cache_manager_->block_manager();
    std::vector<ModelInputItem> batches;
    auto remaining_tokens = config_.max_batched_tokens;

    // decode enqueue
    bool preempted = false;
    for (std::size_t i = 0; i < running_queue_.size() && batches.size() < config_.max_batch_size;) {
        auto& request = running_queue_[i];
        const auto end_pos = request.token_ids().size();
        const auto scheduled_tokens = end_pos - request.num_computed_tokens();
        if (scheduled_tokens == 0) {
            ++i;
            continue;
        }
        if (scheduled_tokens > remaining_tokens) break;
        if (!cache_manager_->allocate(request, scheduled_tokens)) {
            // 已入批的请求都在 i 之前，回收队尾后可重试当前请求。
            results.push_back(preempt());
            preempted = true;
            continue;
        }
        AddToBatch(batches, request, block_manager, end_pos, true);
        metrics_.decode(scheduled_tokens);
        remaining_tokens -= scheduled_tokens;
        ++i;
    }

    // prefill enqueue
    // 抢占当轮先让 decode 继续，被抢占的请求从下一轮再恢复。
    while (!preempted && remaining_tokens > 0 && batches.size() < config_.max_batch_size && !waiting_queue_.empty()) {
        auto& request = waiting_queue_.front();
        const auto prefix_hits = cache_manager_->get_computed_blocks(request);
        // 预算只计未命中的后缀。
        const auto cached_tokens = prefix_hits.empty() ? request.num_computed_tokens() : prefix_hits.size() * block_manager.block_size();
        const auto scheduled_tokens = request.token_ids().size() - cached_tokens;
        if (scheduled_tokens > remaining_tokens) {
            if (!batches.empty()) break; // 先执行已选请求，下轮重新查前缀。
            // 空批次拥有整轮预算；不分块 prefill 时，这条请求无法执行。
            auto failure = RequestResult::error("Prefill needs " + std::to_string(scheduled_tokens) +
                                                    " tokens, max_batched_tokens is " + std::to_string(config_.max_batched_tokens),
                                                request.req_id());
            request.status_ = failure.status;
            results.push_back(std::move(failure));
            waiting_queue_.pop_front();
            continue;
        }
        if (!cache_manager_->try_prepare_prefill(request, prefix_hits)) break;

        AddToBatch(batches, request, block_manager, request.token_ids().size(), false);
        // 只计真正入批的后缀与命中前缀，抢占恢复时也按本轮实际工作量统计。
        metrics_.prefill(scheduled_tokens, cached_tokens);
        remaining_tokens -= scheduled_tokens;
        request.status_ = RequestStatus::kRunning;
        running_queue_.push_back(std::move(request));
        waiting_queue_.pop_front();
    }

    ModelInput input(std::move(batches));
    metrics_.scheduled(start, input.batches().size(), results);
    publish_metrics();
    return input;
}

void Scheduler::update_from_output(const ModelInput& input, const ModelOutput& output, std::vector<RequestResult>& results) {
#ifdef ENABLE_METRICS
    // 按整批结果返回的时点计时，避免按 SSE 合并后的文本块估算 token 间隔。
    const auto now = metrics_.now();
#endif
    // 按 req_id 对齐本轮输入和 Worker 输出，不依赖两边的批次顺序相同。
    const auto& input_batches = input.batches();
    if (output.batches.size() != input_batches.size()) {
        throw std::invalid_argument("Scheduler output does not match the scheduled batch size");
    }
    std::unordered_map<RequestId, const ModelOutputItem*> output_by_id;
    output_by_id.reserve(output.batches.size());
    for (const auto& item : output.batches) output_by_id.emplace(item.req_id, &item);

    auto request = running_queue_.begin();
    for (const auto& item : input_batches) {
        // 找到本轮调度的请求，核对前向开始时的 KV 长度，以及 Worker 是否按要求返回了采样结果。
        const auto req_id = item.req_id().value();
        const auto& result = *output_by_id.at(req_id);
        request = std::find_if(request, running_queue_.end(), [req_id](const Request& queued) {
            return queued.req_id() == req_id;
        });
        if (request == running_queue_.end() || request->num_computed_tokens() != item.kv_len()) {
            throw std::invalid_argument("Model input does not match the running request");
        }
        if (result.sample_token.has_value() != item.need_sample()) {
            throw std::invalid_argument("Worker sample does not match the model input");
        }

        // 本轮输入已完成前向：推进计算位置，发布新写满的 KV 块。刚采出的 token 还没有 KV。
        const bool first_prefill = item.is_prefill() && request->num_generated_tokens() == 0;
        request->mark_tokens_computed(item.num_input_tokens());
        cache_manager_->publish(*request, item.kv_len());
        // EOS 只用于判停，不写入请求，也不回流给调用方。
        const auto token = result.is_eos ? std::nullopt : result.sample_token;
        if (token) {
            request->append_token(*token);
            metrics_.generated();
#ifdef ENABLE_METRICS
            metrics_.latency(now - request->last_token_time_, request->num_generated_tokens() == 1);
            request->last_token_time_ = now;
#endif
        }

        // 命中 EOS 或达到生成上限时，当轮归还 KV 并出队。
        if (result.is_eos || request->num_generated_tokens() >= request->max_new_token()) {
            request->status_ = RequestStatus::kSuccess;
        }
        results.push_back({req_id, request->status_, token, {}});
        if (first_prefill) results.back().cached_prompt_tokens = item.kv_len();
        if (request->status_ == RequestStatus::kSuccess) {
            cache_manager_->release(*request);
            request = running_queue_.erase(request);
            metrics_.completed();
        } else {
            ++request;
        }
    }
    publish_metrics();
}

} // namespace mtensor
