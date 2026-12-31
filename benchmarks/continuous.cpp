#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bench_common.h"
#include "core/profiler/profiler.h"
#include "mini_infer/core/runtime/synchronize.h"
#include "mini_infer/inference/engine.h"

namespace mtensor::bench {
namespace {

struct Input {
    std::vector<std::int32_t> prompt;
    std::size_t output_length;
};

ContinuousSample Measure(Engine& engine, Device device, std::vector<Input>& requests, bool ignore_eos) {
    using Clock = std::chrono::steady_clock;
    ContinuousSample sample{};
    std::size_t expected = 0;
    for (const auto& request : requests) {
        sample.input_tokens += request.prompt.size();
        expected += request.output_length;
    }
    std::size_t completed = 0;
    Synchronize(device);
    const auto start = Clock::now();
    for (auto& request : requests) {
        const auto result = engine.submit(std::move(request.prompt), request.output_length);
        if (!result.req_id) throw std::runtime_error(result.error_message);
    }
    while (engine.has_unfinished_requests()) {
        for (const auto& result : engine.step()) {
            if (result.status == RequestStatus::kError) throw std::runtime_error(result.error_message);
            // 抢占没有输出，最后一个 token 则可能和成功状态一起回流。
            if (result.token_id) ++sample.output_tokens;
            if (result.status == RequestStatus::kSuccess) ++completed;
        }
    }
    Synchronize(device);
    sample.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    if (completed != requests.size()) throw std::runtime_error("Not all continuous requests completed");
    if (ignore_eos && sample.output_tokens != expected) {
        throw std::runtime_error("Continuous generation was truncated; check the context and KV cache capacity");
    }
    return sample;
}

} // namespace

std::vector<ContinuousResult> RunContinuous(const Config& config, const std::vector<ContinuousCase>& cases) {
    const auto& model_config = *config.model_config;
    const auto context = std::min<std::size_t>(config.inference_config.max_seq_len, model_config.context_length);
    const auto block_size = config.inference_config.cache_config.block_size;

    std::vector<ContinuousResult> results;
    std::size_t max_prefixes = 0;
    bool has_short = false;
    for (const auto& test : cases) {
        if (test.max_input > context || test.max_output > context - test.max_input) {
            std::cerr << "Skipping continuous " << (test.random ? "random" : "fixed")
                      << ": exceeds context length\n";
            continue;
        }
        results.push_back({test, {}});
        if (test.min_input <= block_size) has_short = true;
        if (test.max_input > block_size) max_prefixes += test.num_requests;
    }
    if (results.empty()) return {};
    auto inference_config = config.inference_config;
    inference_config.ignore_eos = results.front().test.ignore_eos;
    Engine engine(inference_config, model_config);
    auto execution_env = engine.execution_scope();

    // 跨请求、预热和重复轮次分配唯一首块，避免命中之前留下的 KV。
    max_prefixes *= static_cast<std::size_t>(config.warmup) + config.repeat;
    std::size_t next_prefix = 0;
    std::mt19937 tokens(config.seed);
    std::uniform_int_distribution<std::int32_t> token(0, model_config.vocab_size - 1);
    const auto make_prompt = [&](std::size_t length) {
        std::vector<std::int32_t> ids(length);
        for (auto& id : ids) id = token(tokens);
        if (max_prefixes == 0) return ids;
        // 短 prompt 不会查前缀，但生成后能发布整块；为它们保留一个独立的首 token。
        if (length <= block_size) {
            ids.front() = model_config.vocab_size - 1;
            return ids;
        }
        // 用相同位宽写入请求序号，其余 token 保留随机值。
        auto value = next_prefix++;
        auto largest = max_prefixes - 1;
        for (std::size_t i = 0; i < block_size && (i == 0 || largest > 0); ++i) {
            const std::size_t radix = model_config.vocab_size - (i == 0 && has_short);
            if (radix == 0) throw std::invalid_argument("Cannot separate KV prefixes with a single-token vocabulary");
            ids[i] = static_cast<std::int32_t>(value % radix);
            value /= radix;
            largest /= radix;
        }
        if (value != 0) throw std::invalid_argument("Too many requests for distinct KV prefixes; increase block_size");
        return ids;
    };

    for (auto& result : results) {
        const auto& test = result.test;
        std::uniform_int_distribution<std::size_t> input_length(test.min_input, test.max_input);
        std::uniform_int_distribution<std::size_t> output_length(test.min_output, test.max_output);
        for (int round = -config.warmup; round < config.repeat; ++round) {
            // 各轮复用同一组长度，构造合成请求的时间不计入引擎吞吐。
            std::mt19937 lengths(config.seed);
            std::vector<Input> requests;
            requests.reserve(test.num_requests);
            for (std::size_t i = 0; i < test.num_requests; ++i) {
                requests.push_back({make_prompt(input_length(lengths)), output_length(lengths)});
            }
            profile::Scope range(round < 0 ? profile::Tag::Warmup : profile::Tag::Measure);
            const auto sample = Measure(engine, inference_config.device, requests, test.ignore_eos);
            if (round >= 0) result.samples.push_back(sample);
        }
    }
    return results;
}

} // namespace mtensor::bench
