#include <memory>
#include <stdexcept>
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
    const auto checkpoint_path = ReadPath(base_model, "model_dir", config_path);
    return Engine(checkpoint_path, config);
}

Engine::Engine(const std::filesystem::path& checkpoint_path, const InferenceConfig& config) : config_(config) {
    config_.validate();
    worker_ = std::make_unique<Worker>(checkpoint_path, static_cast<int>(config_.max_batch_size), config_.device);
    const auto& model_config = worker_->model_config();
    blocks_ = std::make_unique<BlockManager>(config_.kv_cache_budget_bytes, config_.block_size, model_config.layers,
                                             model_config.channels, Dtype::kFloat32, config_.device);
    scheduler_ = std::make_unique<Scheduler>(*blocks_, config_.max_batch_size);
}

Engine::~Engine() = default;

std::size_t Engine::submit(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    
}

std::vector<GeneratedToken> Engine::step() {
    throw std::logic_error("Engine::step is not implemented");
}

} // namespace mtensor
