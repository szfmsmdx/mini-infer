#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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
                        std::to_string(blocks.num_blocks() * blocks.block_size()) + " tokens  dtype=" +
                        dtype_name(block_manager_config.kv_cache_dtype));
    }
}

RequestResult Scheduler::add_request(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    // 校验 prompt，确定生成上限，将新请求加入 waiting_queue_。
    if (prompt.empty()) return RequestResult::error("Prompt is empty");
    const auto& blocks = cache_manager_->block_manager();
    const auto capacity = blocks.num_blocks() * blocks.block_size();
    if (prompt.size() > capacity) return RequestResult::error("Prompt exceeds KV cache capacity");
    // 最后一个生成的 token 直接返回，无需为它写 KV。
    const auto limit = std::min(max_new_token, capacity - prompt.size() + 1);
    // 等到调度 prefill 时再查前缀、分配块。
    auto& request = waiting_queue_.emplace_back(std::move(prompt), limit);
#ifdef ENABLE_METRICS
    request.last_token_time_ = metrics_.now();
#endif
    publish_metrics();
    return {request.req_id(), request.status_, std::nullopt, {}};
}

RequestResult Scheduler::cancel_request(Request& request) {
    // 标记请求已取消，释放它持有的 KV 块。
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
    // 批量取消 running_queue_ 和 waiting_queue_ 中指定的请求。
    std::vector<RequestResult> results;
    if (req_ids.empty()) return results;
    if (req_ids.size() == 1) {
        if (auto result = cancel(req_ids.front())) results.push_back(std::move(*result));
        return results;
    }

    // 同一请求只取消一次。
    const std::unordered_set<RequestId> ids(req_ids.begin(), req_ids.end());
    results.reserve(ids.size());
    for (auto* queue : {&running_queue_, &waiting_queue_}) {
        // 把保留的请求依次前移，最后统一删除队尾。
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
    // 抢占 running_queue_ 的队尾请求，将它移到 waiting_queue_ 队首。
    auto& request = waiting_queue_.emplace_front(std::move(running_queue_.back()));
    running_queue_.pop_back();
    cache_manager_->release(request);
    // 只重置计算进度。恢复时用原 prompt 和已生成的 token 重新匹配前缀。
    request.reset_computed_tokens();
    request.status_ = RequestStatus::kWaiting;
    return {request.req_id(), request.status_, std::nullopt, {}};
}

ModelInput Scheduler::schedule(std::vector<RequestResult>& results) {
    // 选出本轮要执行的请求，准备 KV 块并构造模型输入。
    const auto start = metrics_.now();
    results.clear();
    const auto& block_manager = cache_manager_->block_manager();
    std::vector<ModelInputItem> batches;
    auto remaining_tokens = config_.max_batched_tokens;

    // 1. 调整 running_queue_：decode 在前，chunk prefill 在后，组内顺序不变。
    if (config_.chunk_size > 0) {
        std::stable_partition(running_queue_.begin(), running_queue_.end(),
                              [](const Request& req) { return !req.is_prefill(); });
    }

    BatchPrefixes batch_prefixes;
    bool preempted = false;
    while (remaining_tokens > 0 && batches.size() < config_.max_batch_size) {
        // 2. 先从 running_queue_ 取请求，再从 waiting_queue_ 取队首。
        const bool from_waiting = batches.size() == running_queue_.size();
        if (from_waiting && (preempted || waiting_queue_.empty())) break;
        auto& request = from_waiting ? waiting_queue_.front() : running_queue_[batches.size()];

        // 3. 匹配前缀，确定本轮要计算的 token 范围。
        const bool prefill = request.is_prefill();
        const auto prefix_hits = prefill ? cache_manager_->match_prefix(request, batch_prefixes) : std::vector<BlockId>{};
        const auto hit_tokens = prefix_hits.size() * block_manager.block_size();
        const auto kv_len = request.num_computed_tokens() + hit_tokens;

        auto scheduled_tokens = request.token_ids().size() - kv_len;
        if (config_.chunk_size > 0) {
            scheduled_tokens = std::min({scheduled_tokens, config_.chunk_size, remaining_tokens});
        } else if (scheduled_tokens > remaining_tokens) {
            if (!batches.empty()) break; // 下轮重新匹配前缀。
            // 关闭分块时，整轮预算也放不下的请求无法执行。
            results.push_back(RequestResult::error("Prefill needs " + std::to_string(scheduled_tokens) +
                                                       " tokens, max_batched_tokens is " + std::to_string(config_.max_batched_tokens),
                                                   request.req_id()));
            waiting_queue_.pop_front();
            continue;
        }

        // 4. 分配 KV 块。容量不足时，根据请求来源决定等待还是抢占。
        const bool ready = prefill ? cache_manager_->try_prepare_prefill(request, prefix_hits, scheduled_tokens, batch_prefixes)
                                   : cache_manager_->allocate(request, scheduled_tokens);
        if (!ready) {
            if (from_waiting) break;
            // 抢占队尾，重试当前请求。
            results.push_back(preempt());
            preempted = true;
            continue;
        }

        // 5. 将请求加入 batch，扣除本轮实际计算的 token 数。
        // 后续请求可能共享本请求写满的页，须在共享前检查写权限并取得页表。
        const bool need_sample = kv_len + scheduled_tokens == request.token_ids().size() &&
                                 request.num_generated_tokens() < request.max_new_token();
        batches.emplace_back(scheduled_tokens, kv_len, block_manager.block_table(request.block_ids(), kv_len),
                             !prefill, request.req_id(), need_sample);
        if (prefill) {
            metrics_.prefill(scheduled_tokens, hit_tokens);
        } else {
            metrics_.decode(scheduled_tokens);
        }
        remaining_tokens -= scheduled_tokens;

        // 6. 将首次入批或抢占恢复的请求移入 running_queue_。
        if (from_waiting) {
            request.status_ = RequestStatus::kRunning;
            running_queue_.push_back(std::move(request));
            waiting_queue_.pop_front();
        }
    }

    // 7. 入批顺序与 running_queue_ 的前缀一致。总长度确定后，只分配一次 CPU Tensor。
    const auto total = config_.max_batched_tokens - remaining_tokens;
    if (total > std::numeric_limits<int>::max()) throw std::out_of_range("Batch exceeds the supported token range");
    Tensor ids;
    if (total) {
        // TODO: 若 token ID 上传成为瓶颈，再评估复用页锁定内存并异步上传。
        ids = Tensor({static_cast<int>(total)}, Dtype::kInt32);
        auto* dst = static_cast<std::int32_t*>(ids.data_ptr());
        for (std::size_t i = 0; i < batches.size(); ++i) {
            const auto& item = batches[i];
            dst = running_queue_[i].copy_input_tokens(dst, item.kv_len(), item.num_input_tokens());
        }
    }
    ModelInput input(std::move(batches), std::move(ids));
    metrics_.scheduled(start, input.batches().size(), results);
    publish_metrics();
    return input;
}

void Scheduler::update_from_output(const ModelInput& input, const ModelOutput& output, std::vector<RequestResult>& results) {
    // 用 Worker 输出更新请求进度和状态，将本轮执行结果追加到 results。
#ifdef ENABLE_METRICS
    // 按整批结果返回的时点计时，避免按 SSE 合并后的文本块估算 token 间隔。
    const auto now = metrics_.now();
#endif
    const auto& input_batches = input.batches();
    if (output.batches.size() != input_batches.size()) {
        throw std::invalid_argument("Scheduler output does not match the scheduled batch size");
    }
    // Worker 输出顺序可能与输入不同，按 req_id 匹配。
    std::unordered_map<RequestId, const ModelOutputItem*> output_by_id;
    output_by_id.reserve(output.batches.size());
    for (const auto& item : output.batches) output_by_id.emplace(item.req_id, &item);

    auto request = running_queue_.begin();
    // 按 input_batches 的顺序提交 KV，让写入共享前缀的请求先提交。
    for (const auto& item : input_batches) {
        const auto req_id = item.req_id().value();
        const auto& result = *output_by_id.at(req_id);
        request = std::find_if(request, running_queue_.end(), [req_id](const Request& queued) {
            return queued.req_id() == req_id;
        });
        if (request == running_queue_.end()) {
            throw std::invalid_argument("Model input does not match the running request");
        }
        if (result.sample_token.has_value() != item.need_sample()) {
            throw std::invalid_argument("Worker sample does not match the model input");
        }

        // 刚采出的 token 还没有 KV，不计入本轮进度。
        cache_manager_->commit(*request, item.kv_len(), item.num_input_tokens());
        const bool finished_input = request->num_computed_tokens() == request->token_ids().size();
        // EOS 只用于判停，不追加到请求，也不返回给调用方。
        const auto token = result.is_eos ? std::nullopt : result.sample_token;
        if (token) {
            request->append_token(*token);
            metrics_.generated();
#ifdef ENABLE_METRICS
            metrics_.latency(now - request->last_token_time_, request->num_generated_tokens() == 1);
            request->last_token_time_ = now;
#endif
        }

        // max_new_token 为 0 时也要算完最后一个 chunk。
        if (finished_input && (result.is_eos || request->num_generated_tokens() >= request->max_new_token())) {
            request->status_ = RequestStatus::kSuccess;
        }
        results.push_back({req_id, request->status_, token, {}});
        if (!request->reported_prompt_cache_) {
            results.back().cached_prompt_tokens = item.kv_len();
            request->reported_prompt_cache_ = true;
        }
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
