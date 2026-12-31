#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bench_common.h"
#include "core/profiler/profiler.h"
#include "inference/block_manager.h"
#include "inference/worker.h"
#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/core/runtime/synchronize.h"
#include "mini_infer/inference/model_input.h"

namespace mtensor::bench {
namespace {

using Clock = std::chrono::steady_clock;

const char* SkipReason(const ModelCase& test, const InferenceConfig& config, std::size_t context) {
    const auto& scheduler = config.scheduler_config;
    if (test.batch_size == 0 || (test.prefill == 0 && test.decode == 0)) {
        throw std::invalid_argument("Benchmark needs a nonempty batch and at least one token");
    }
    if (test.batch_size > scheduler.max_batch_size) return "exceeds max_batch_size";
    if (test.depth > context || test.prefill > context - test.depth ||
        test.decode > context - test.depth - test.prefill) {
        return "exceeds context length";
    }
    // depth 单独预填一次；计时段的 Prefill 和每步 Decode 都必须整批放得下。
    const auto limit = std::min<std::size_t>(scheduler.max_batched_tokens, std::numeric_limits<int>::max());
    if (std::max({test.depth, test.prefill, std::size_t{1}}) > limit / test.batch_size) {
        return "exceeds per-step token budget";
    }
    return nullptr;
}

ModelResult Measure(const Config& config, const ModelCase& test, bool fixed, Worker& worker,
                    int vocab_size, const KVBlockTable& pages, std::size_t pages_per_seq) {
    const auto device = config.inference_config.device;
    const auto block_size = config.inference_config.cache_config.block_size;
    std::mt19937 rng(config.seed);
    std::uniform_int_distribution<std::int32_t> token(0, vocab_size - 1);
    const auto tokens = [&](std::size_t length) {
        std::vector<std::int32_t> ids(test.batch_size * length);
        for (auto& id : ids) id = token(rng);
        return ids;
    };
    const auto forward = [&](std::size_t kv_len, const std::vector<std::int32_t>& ids, bool decode) {
        const auto count = ids.size() / test.batch_size;
        const auto visible = (kv_len + count - 1) / block_size + 1;
        Tensor packed(ids.data(), {static_cast<int>(ids.size())}, Dtype::kInt32);
        std::vector<ModelInputItem> items;
        items.reserve(test.batch_size);
        for (std::size_t i = 0; i < test.batch_size; ++i) {
            const auto first = pages.addresses.begin() + i * pages_per_seq;
            items.emplace_back(count, kv_len, KVBlockTable{pages.dtype, {first, first + visible}, pages.device},
                               decode, i, /*need_sample=*/false);
        }
        worker.execute(ModelInput(std::move(items), std::move(packed)));
        Synchronize(device);
    };

    ModelResult result{test, {}, worker.model_load_ms()};
    for (int round = -config.warmup; round < config.repeat; ++round) {
        // 整批独占 KV 页，不发布前缀。每轮从位置 0 写起，不会复用前一轮的历史。
        if (test.depth)
            forward(0, tokens(test.depth), false);
        else
            Synchronize(device);

        profile::Scope range(round < 0 ? profile::Tag::Warmup : profile::Tag::Measure);
        auto start = Clock::now();
        if (test.prefill) {
            const auto prompt = tokens(test.prefill);
            // llama-batched-bench 在构造完主机端 prompt 后开始计时，llama-bench 在构造前。
            if (fixed) start = Clock::now();
            forward(test.depth, prompt, false);
        }
        const auto split = test.prefill ? Clock::now() : start;
        for (std::size_t step = 0; step < test.decode; ++step) {
            forward(test.depth + test.prefill + step, tokens(1), true);
        }
        const auto end = test.decode ? Clock::now() : split;
        if (round >= 0) {
            using std::chrono::duration_cast;
            using std::chrono::nanoseconds;
            result.samples.push_back({duration_cast<nanoseconds>(split - start).count(),
                                      duration_cast<nanoseconds>(end - split).count()});
        }
    }
    return result;
}

} // namespace

std::vector<ModelResult> RunModelBench(const Config& config, const std::vector<ModelCase>& cases, bool fixed) {
    if (cases.empty()) return {};
    const auto& model_config = *config.model_config;
    const auto context = std::min<std::size_t>(config.inference_config.max_seq_len, model_config.context_length);
    // latency 和 fixed 绕过 Scheduler，depth 和 prefill 都按整段提交给 Worker。
    auto inference = config.inference_config;
    inference.scheduler_config.chunk_size = 0;
    ScopedEnvironment execution_env(inference.device, inference.runtime_config);
    Worker worker(inference, model_config);
    BlockManager blocks({inference, model_config, worker.compute_kv_cache_budget()});
    std::vector<ModelResult> results;
    for (const auto& test : cases) {
        const auto skip = [&](const char* reason) {
            std::cerr << "Skipping prefill=" << test.prefill << " decode=" << test.decode
                      << " depth=" << test.depth << " batch_size=" << test.batch_size << ": " << reason << '\n';
        };
        if (const auto* reason = SkipReason(test, config.inference_config, context)) {
            skip(reason);
            continue;
        }
        const auto pages_per_seq = (test.depth + test.prefill + test.decode - 1) / blocks.block_size() + 1;
        const auto ids = blocks.allocate_block(test.batch_size * pages_per_seq);
        if (!ids) {
            skip("insufficient KV cache blocks");
            continue;
        }
        results.push_back(Measure(config, test, fixed, worker, model_config.vocab_size,
                                  blocks.block_table(*ids, 0), pages_per_seq));
        for (const auto id : *ids) blocks.release_block(id);
    }
    return results;
}

} // namespace mtensor::bench
