#include <stdexcept>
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
            batches.emplace_back(request.next_input_tokens(scheduled_tokens, device), kv_len,
                                 block_manager.block_addresses(request.block_ids(), kv_len), true);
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
                             block_manager.block_addresses(request.block_ids(), kv_len), false);
        running_queue_.push_back(std::move(request));
        waiting_queue_.pop_front();
    }

    return ModelInput(std::move(batches));
}

Events Scheduler::update_from_output(const ModelInput& input, const StepResult& output) {
    throw std::logic_error("Scheduler::update_from_output is not implemented");
}

} // namespace mtensor
