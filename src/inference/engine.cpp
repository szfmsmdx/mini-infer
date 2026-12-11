#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "mini_infer/inference/engine.h"
#include "mini_infer/config/config_parser.h"
#include "inference/scheduler.h"
#include "inference/worker.h"

namespace mtensor {

Engine StartEngine(const std::filesystem::path& config_path) {
    const auto root = ReadYamlConfig(config_path);
    const auto config = InferenceConfig::load_from_yaml(GetNode(root, "setting"));
    const auto base_model = GetNode(GetNode(root, "model_spec"), "base_model");
    const auto model_path = ReadPath(base_model, "model_dir", config_path);
    return Engine(model_path, config);
}

Engine::Engine(const std::filesystem::path& model_path, const InferenceConfig& config)
    : config_(config) {
    config_.validate();
    auto& scheduler_config = config_.scheduler_config;
    worker_ = std::make_unique<Worker>(model_path, static_cast<int>(scheduler_config.max_batch_size), config_.device);
    const auto& model_config = worker_->model_config();
    config_.max_seq_len = std::min(config_.max_seq_len, static_cast<std::size_t>(model_config.context_length));

    auto& block_manager_config = scheduler_config.block_manager_config;
    block_manager_config.budget_bytes = worker_->compute_kv_cache_budget(
        config_.max_seq_len, block_manager_config.block_size,
        scheduler_config.max_batched_tokens, block_manager_config.kv_cache_ratio);
    block_manager_config.num_layers = model_config.layers;
    block_manager_config.kv_width = model_config.num_key_value_heads * model_config.head_dim;
    block_manager_config.device = config_.device;
    scheduler_ = std::make_unique<Scheduler>(scheduler_config);
}

Engine::~Engine() = default;

RequestResult Engine::submit(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    if (prompt.size() > config_.max_seq_len) return RequestResult::error("Prompt exceeds the context limit");
    const auto vocab_size = worker_->model_config().vocab_size;
    for (const auto token : prompt) {
        if (token < 0 || token >= vocab_size) return RequestResult::error("Prompt token is outside the vocabulary");
    }
    const auto limit = std::min(max_new_token, config_.max_seq_len - prompt.size());
    return scheduler_->add_request(std::move(prompt), limit);
}

std::optional<RequestResult> Engine::cancel(RequestId req_id) {
    return scheduler_->cancel(req_id);
}

bool Engine::has_unfinished_requests() const {
    return scheduler_->has_unfinished_requests();
}

std::vector<RequestResult> Engine::step() {
    std::vector<RequestResult> results;
    const auto input = scheduler_->schedule(results);
    if (!input.batches().empty()) {
        scheduler_->update_from_output(input, worker_->execute(input), results);
    }
    return results;
}

} // namespace mtensor
