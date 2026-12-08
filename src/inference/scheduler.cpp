#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "inference/scheduler.h"
#include "inference/cache_manager.h"
#include "inference/request.h"

namespace mtensor {

Scheduler::Scheduler(CacheManager& cache_manager, std::size_t batch_size)
    : cache_manager_(cache_manager), max_batch_size_(batch_size) {
    if (batch_size == 0) throw std::invalid_argument("batch_size must be positive");
}

void Scheduler::add_request(Request request) {
    waiting_queue_.push_back(std::move(request));
}

bool Scheduler::has_unfinished_requests() const {
    return !waiting_queue_.empty() || !running_queue_.empty();
}

ModelInput Scheduler::schedule() {
    const auto& block_manager = cache_manager_.block_manager();
    const auto device = block_manager.device();
    if (block_manager.dtype() != Dtype::kFloat32) {
        throw std::invalid_argument("Scheduler paged inference requires FP32 KV blocks");
    }
    std::vector<ModelInputItem> batches;

    // decode enqueue
    for (auto& request : running_queue_) {
        if (batches.size() == max_batch_size_) break;
        const auto kv_len = request.num_computed_tokens();
        const auto scheduled_tokens = request.token_ids().size() - kv_len;
        if (scheduled_tokens != 0 && cache_manager_.allocate(request, scheduled_tokens)) {
            const bool need_sample = request.token_ids().size() - request.prompt_len() < request.max_new_token();
            batches.emplace_back(request.next_input_tokens(scheduled_tokens, device), kv_len,
                                 block_manager.block_addresses(request.block_ids(), kv_len), true,
                                 request.req_id(), need_sample);
        }
    }

    // prefill enqueue
    while (batches.size() < max_batch_size_ && !waiting_queue_.empty()) {
        auto& request = waiting_queue_.front();
        if (request.prompt_len() == 0) throw std::invalid_argument("Cannot schedule an empty prompt");
        if (!cache_manager_.try_prepare_prefill(request)) break;

        const auto kv_len = request.num_computed_tokens();
        const auto scheduled_tokens = request.prompt_len() - kv_len;
        batches.emplace_back(request.next_input_tokens(scheduled_tokens, device), kv_len,
                             block_manager.block_addresses(request.block_ids(), kv_len), false,
                             request.req_id(), request.max_new_token() != 0);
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

        const auto generated = request->token_ids().size() - request->prompt_len();
        if (generated >= request->max_new_token()) {
            cache_manager_.release(*request);
            request = running_queue_.erase(request);
        } else {
            ++request;
        }
    }
}

} // namespace mtensor
