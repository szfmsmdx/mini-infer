#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "inference/scheduler.h"
#include "inference/block_manager.h"
#include "inference/request.h"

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

Scheduler::Scheduler(BlockManager& blocks, std::size_t max_batch_size, std::size_t max_batched_tokens)
    : cache_manager_(blocks), max_batch_size_(max_batch_size), max_batched_tokens_(max_batched_tokens) {
    if (max_batch_size == 0) throw std::invalid_argument("max_batch_size must be positive");
    if (max_batched_tokens == 0) throw std::invalid_argument("max_batched_tokens must be positive");
}

RequestId Scheduler::add_request(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    const auto& blocks = cache_manager_.block_manager();
    const auto capacity = blocks.num_blocks() * blocks.block_size();
    if (prompt.size() > capacity) throw std::length_error("Prompt exceeds KV cache capacity");
    // 最后一个生成的 token 直接返回，无需为它写 KV。
    const auto limit = std::min(max_new_token, capacity - prompt.size() + 1);
    return add_request(Request(std::move(prompt), limit));
}

RequestId Scheduler::add_request(Request request) {
    return waiting_queue_.emplace_back(std::move(request)).req_id();
}

void Scheduler::cancel(RequestId req_id) {
    for (auto* queue : {&running_queue_, &waiting_queue_}) {
        const auto it = std::find_if(queue->begin(), queue->end(),
                                     [req_id](const Request& req) { return req.req_id() == req_id; });
        if (it == queue->end()) continue;
        cache_manager_.release(*it);
        queue->erase(it);
        return;
    }
}

bool Scheduler::has_unfinished_requests() const {
    return !waiting_queue_.empty() || !running_queue_.empty();
}

void Scheduler::preempt() {
    // preempt 尚未入队的 running queue 队尾请求
    auto& request = waiting_queue_.emplace_front(std::move(running_queue_.back()));
    running_queue_.pop_back();
    cache_manager_.release(request);
    request.reset_computed_tokens();
}

ModelInput Scheduler::schedule() {
    const auto& block_manager = cache_manager_.block_manager();
    if (block_manager.dtype() != Dtype::kFloat32) {
        throw std::invalid_argument("Scheduler paged inference requires FP32 KV blocks");
    }
    std::vector<ModelInputItem> batches;
    auto remaining_tokens = max_batched_tokens_;

    // decode enqueue
    const auto max_kv_tokens = block_manager.num_blocks() * block_manager.block_size();
    bool preempted = false;
    for (std::size_t i = 0; i < running_queue_.size() && batches.size() < max_batch_size_;) {
        auto& request = running_queue_[i];
        const auto end_pos = request.token_ids().size();
        const auto scheduled_tokens = end_pos - request.num_computed_tokens();
        if (scheduled_tokens == 0) {
            ++i;
            continue;
        }
        if (end_pos > max_kv_tokens) throw std::length_error("Decode exceeds KV cache capacity");
        if (scheduled_tokens > remaining_tokens) break;
        if (!cache_manager_.allocate(request, scheduled_tokens)) {
            // 已入批的请求都在 i 之前，回收队尾后可重试当前请求。
            preempt();
            preempted = true;
            continue;
        }
        AddToBatch(batches, request, block_manager, end_pos, true);
        remaining_tokens -= scheduled_tokens;
        ++i;
    }

    // prefill enqueue
    // 抢占当轮先让 decode 继续，被抢占的请求从下一轮再恢复。
    while (!preempted && remaining_tokens > 0 && batches.size() < max_batch_size_ && !waiting_queue_.empty()) {
        auto& request = waiting_queue_.front();
        const auto prefix_hits = cache_manager_.get_computed_blocks(request);
        // 预算只计未命中的后缀；整段装不下时保持队列和 KV 块不变。
        const auto cached_tokens = prefix_hits.empty() ? request.num_computed_tokens() : prefix_hits.size() * block_manager.block_size();
        const auto scheduled_tokens = request.token_ids().size() - cached_tokens;
        if (scheduled_tokens > max_batched_tokens_) throw std::length_error("Prefill exceeds max_batched_tokens");
        if (scheduled_tokens > remaining_tokens || !cache_manager_.try_prepare_prefill(request, prefix_hits)) break;

        AddToBatch(batches, request, block_manager, request.token_ids().size(), false);
        remaining_tokens -= scheduled_tokens;
        running_queue_.push_back(std::move(request));
        waiting_queue_.pop_front();
    }

    return ModelInput(std::move(batches));
}

void Scheduler::update_from_output(const ModelInput& input, const ModelOutput& output) {
    const auto& input_batches = input.batches();
    if (output.batches.size() != input_batches.size()) {
        throw std::invalid_argument("Scheduler output does not match the scheduled batch size");
    }
    std::unordered_map<RequestId, const ModelOutputItem*> output_by_id;
    output_by_id.reserve(output.batches.size());
    for (const auto& item : output.batches) output_by_id.emplace(item.req_id, &item);

    auto request = running_queue_.begin();
    for (const auto& item : input_batches) {
        const auto req_id = item.req_id().value();
        const auto& sample_token = output_by_id.at(req_id)->sample_token;
        request = std::find_if(request, running_queue_.end(), [req_id](const Request& queued) {
            return queued.req_id() == req_id;
        });
        if (request == running_queue_.end() || request->num_computed_tokens() != item.kv_len()) {
            throw std::invalid_argument("Model input does not match the running request");
        }
        if (sample_token.has_value() != item.need_sample()) {
            throw std::invalid_argument("Worker sample does not match the model input");
        }

        request->mark_tokens_computed(item.num_input_tokens());
        cache_manager_.publish(*request, item.kv_len());
        if (sample_token) request->append_token(*sample_token);

        if (request->num_generated_tokens() >= request->max_new_token()) {
            cache_manager_.release(*request);
            request = running_queue_.erase(request);
        } else {
            ++request;
        }
    }
}

} // namespace mtensor
