#include <algorithm>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mini_infer/inference/engine.h"
#include "core/profiler/profiler.h"
#include "mini_infer/config/config_parser.h"
#include "inference/block_manager.h"
#include "inference/scheduler.h"
#include "inference/worker.h"
#include "utils/logger.h"

namespace mtensor {

Engine StartEngine(const std::filesystem::path& config_path) {
    const auto root = ReadYamlConfig(config_path);
    const auto inference_config = LoadInferenceConfig(GetNode(root, "setting"));
    const auto model_config = LoadModelConfig(GetNode(root, "model_spec"), config_path);
    return Engine(inference_config, *model_config);
}

Engine::Engine(const InferenceConfig& inference_config, const ModelConfig& model_config, profile::Metrics* metrics)
    : device_(inference_config.device), runtime_config_(inference_config.runtime_config) {
    // 加载、打包和内存试跑共用构造线程的环境，构造结束后恢复。
    auto startup_env = initialize_runtime(inference_config, model_config);
    if (logger.has_server_output()) {
        logger.progress("Worker | Loading weights from " + model_config.model_dir.u8string());
    }
    worker_ = std::make_unique<Worker>(inference_config, model_config);
    logger.progress("Worker | model_load_ms=" + std::to_string(worker_->model_load_ms()) + ", profiling prefill memory");
    const auto budget_bytes = worker_->compute_kv_cache_budget();
    const BlockManagerConfig block_manager_config(inference_config, model_config, budget_bytes);
    scheduler_ = std::make_unique<Scheduler>(inference_config.scheduler_config, block_manager_config, metrics);
}

ScopedEnvironment Engine::initialize_runtime(const InferenceConfig& inference_config, const ModelConfig& model_config) {
    inference_config.validate();
    model_config.validate();
    max_seq_len_ = std::min<std::size_t>(inference_config.max_seq_len, model_config.context_length);

    const auto& scheduler_config = inference_config.scheduler_config;
    // 关闭分块时，抢占恢复可能需要在一轮内重算整条序列。
    if (scheduler_config.chunk_size == 0 && scheduler_config.max_batched_tokens < max_seq_len_) {
        throw std::invalid_argument("max_batched_tokens must be at least max_seq_len");
    }

    vocab_size_ = model_config.vocab_size;

    if (logger.has_server_output()) {
        const auto token_budget = scheduler_config.max_batched_tokens == std::numeric_limits<std::size_t>::max()
                                      ? "unlimited"
                                      : std::to_string(scheduler_config.max_batched_tokens);
        logger.progress("Engine | max_seq_len=" + std::to_string(max_seq_len_) +
                        " max_batch_size=" + std::to_string(scheduler_config.max_batch_size) +
                        " max_batched_tokens=" + token_budget +
                        " chunk_size=" + std::to_string(scheduler_config.chunk_size));
    }
    return execution_scope();
}

Engine::~Engine() = default;

ScopedEnvironment Engine::execution_scope() const {
    return ScopedEnvironment(device_, runtime_config_);
}

RequestResult Engine::submit(std::vector<std::int32_t> prompt, std::size_t max_new_token) {
    if (prompt.size() > max_seq_len_) return RequestResult::error("Prompt exceeds the context limit");
    for (const auto token : prompt) {
        if (token < 0 || token >= vocab_size_) return RequestResult::error("Prompt token is outside the vocabulary");
    }
    const auto limit = std::min(max_new_token, max_seq_len_ - prompt.size());
    return scheduler_->add_request(std::move(prompt), limit);
}

std::optional<RequestResult> Engine::cancel(RequestId req_id) {
    return scheduler_->cancel(req_id);
}

std::vector<RequestResult> Engine::cancel(const std::vector<RequestId>& req_ids) {
    return scheduler_->cancel(req_ids);
}

bool Engine::has_unfinished_requests() const {
    return scheduler_->has_unfinished_requests();
}

std::vector<GenerationResult> Engine::run() {
    if (!has_unfinished_requests()) return {};
    auto execution_env = execution_scope();
    std::unordered_map<RequestId, std::vector<std::int32_t>> tokens;
    std::vector<GenerationResult> results;
    while (has_unfinished_requests()) {
        for (auto& result : step()) {
            const auto id = result.req_id.value();
            auto& token_ids = tokens[id];
            // 最后一轮可能同时返回 token 和终态，先收下 token 再结束请求。
            if (result.token_id) token_ids.push_back(*result.token_id);
            if (!result.is_finished()) continue;
            results.push_back({id, result.status, std::move(token_ids), std::move(result.error_message)});
            tokens.erase(id);
        }
    }

    // 请求 ID 按提交顺序递增，短请求可能先完成。
    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) { return a.req_id < b.req_id; });
    return results;
}

std::vector<RequestResult> Engine::step() noexcept {
    try {
        profile::Scope step(profile::Tag::Step);
        std::vector<RequestResult> results;

        profile::Scope schedule(profile::Tag::Schedule);
        const auto input = scheduler_->schedule(results);
        schedule.finish();
        if (input.batches().empty()) return results;

        const auto output = worker_->execute(input);
        profile::Scope update(profile::Tag::Update);
        scheduler_->update_from_output(input, output, results);
        return results;
    } catch (const std::exception& error) {
        logger.error(std::string("Engine | Step failed: ") + error.what());
        std::terminate();
    } catch (...) {
        logger.error("Engine | Step failed: unknown exception");
        std::terminate();
    }
}

} // namespace mtensor
