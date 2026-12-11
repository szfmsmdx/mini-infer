#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/inference/engine.h"
#include "mini_infer/config/config_parser.h"
#include "inference/block_manager.h"
#include "inference/scheduler.h"
#include "inference/worker.h"
#include "mini_infer/inference/model_output.h"

namespace mtensor {
namespace {

std::vector<GeneratedToken> CollectGeneratedTokens(const ModelOutput& output) {
    std::vector<GeneratedToken> tokens;
    tokens.reserve(output.batches.size());
    for (const auto& item : output.batches) {
        if (item.sample_token.has_value()) {
            tokens.push_back({item.req_id, *item.sample_token});
        }
    }
    return tokens;
}

} // namespace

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
    worker_ = std::make_unique<Worker>(model_path, static_cast<int>(config_.max_batch_size), config_.device);
    const auto& model_config = worker_->model_config();
    config_.max_seq_len = std::min(config_.max_seq_len, static_cast<std::size_t>(model_config.context_length));
    const auto budget_bytes = worker_->compute_kv_cache_budget(config_.max_seq_len, config_.block_size,
                                                               config_.kv_cache_ratio, config_.max_batched_tokens);
    blocks_ = std::make_unique<BlockManager>(budget_bytes, config_.block_size, model_config.layers,
                                             model_config.num_key_value_heads * model_config.head_dim,
                                             Dtype::kFloat32, config_.device);
    scheduler_ = std::make_unique<Scheduler>(*blocks_, config_.max_batch_size, config_.max_batched_tokens);
}

Engine::~Engine() = default;

std::size_t Engine::submit(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    if (prompt.size() > config_.max_seq_len) throw std::length_error("Prompt exceeds the context limit");
    const auto vocab_size = worker_->model_config().vocab_size;
    for (const auto token : prompt) {
        if (token < 0 || token >= vocab_size) throw std::out_of_range("Prompt token is outside the vocabulary");
    }
    const auto limit = std::min(max_new_token, config_.max_seq_len - prompt.size());
    return scheduler_->add_request(std::move(prompt), limit);
}

void Engine::cancel(std::size_t req_id) {
    scheduler_->cancel(req_id);
}

bool Engine::has_unfinished_requests() const {
    return scheduler_->has_unfinished_requests();
}

std::vector<GeneratedToken> Engine::step() {
    const auto input = scheduler_->schedule();
    if (input.batches().empty()) return {};

    const auto output = worker_->execute(input);
    auto tokens = CollectGeneratedTokens(output);
    scheduler_->update_from_output(input, output);
    return tokens;
}

} // namespace mtensor
