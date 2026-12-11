#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include <yaml-cpp/yaml.h>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/runtime/memory_pool.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "core/runtime/memory.h"
#include "inference/cache_manager.h"
#include "inference/request.h"
#include "inference/scheduler.h"

namespace {

using namespace mtensor;

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Error, typename F>
void CheckThrows(F run, const char* message) {
    try {
        run();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void CheckNear(const Tensor& actual, const Tensor& expected, const char* message, float tolerance = 2e-6f) {
    Check(actual.shape() == expected.shape(), message);
    const Tensor packed_actual = actual.to(Device::kCPU).contiguous();
    const Tensor packed_expected = expected.to(Device::kCPU).contiguous();
    const auto* a = static_cast<const float*>(packed_actual.data_ptr());
    const auto* b = static_cast<const float*>(packed_expected.data_ptr());
    for (std::size_t i = 0; i < actual.numel(); ++i) {
        Check(std::abs(a[i] - b[i]) <= tolerance, message);
    }
}

constexpr std::size_t kBlockSize = 4;

void CheckProfileMemoryPeak(Device device) {
    const auto& allocator = GetAllocator(device);
    const auto live = allocator.allocate(4096);
    const auto stats = [device] {
        return device == Device::kCPU ? GetCPUMemoryStats() : GetCUDAMemoryStats();
    };
    const auto baseline = stats().allocated_bytes;
    const auto peak = MeasureDeviceMemoryPeak(device, [&] {
        // 每个临时块在分号处归还。第二块更大，不能复用第一块；池仍保留两块。
        allocator.allocate(1024);
        allocator.allocate(2048);
    });
    Check(peak == 3072, "profile counts reserved bytes and excludes pre-existing storage");
    Check(stats().allocated_bytes == baseline && stats().cached_bytes == 0, "profile releases only cached blocks");

    CheckThrows<std::runtime_error>([&] {
        MeasureDeviceMemoryPeak(device, [&] {
            const auto temporary = allocator.allocate(1024);
            throw std::runtime_error("interrupted forward");
        });
    },
                                    "profile must propagate a failed forward");
    Check(stats().allocated_bytes == baseline && stats().cached_bytes == 0, "failed profile cleans up its blocks");
    Check(MeasureDeviceMemoryPeak(device, [] {}) == 0, "profiling can restart after a failed forward");
}

void CheckBlockPoolStorage(Device device) {
    const auto stats = [device] { return device == Device::kCPU ? GetCPUMemoryStats() : GetCUDAMemoryStats(); };
    const auto before = stats();
    {
        // 每页 64 字节；CUDA 页起点按 256 字节对齐。
        BlockManager blocks(512, kBlockSize, 1, 2, Dtype::kFloat32, device);
        const std::size_t stride = device == Device::kCPU ? 64 : 256;
        Check(blocks.num_blocks() == 512 / stride, "profile budget includes block alignment");
        const auto ids = blocks.allocate_block(blocks.num_blocks()).value();
        const auto addresses = blocks.block_addresses(ids, 0);
        const auto base = reinterpret_cast<std::uintptr_t>(addresses.front());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            Check(reinterpret_cast<std::uintptr_t>(addresses[i]) == base + ids[i] * stride, "KV page address by block ID");
        }
        Check(stats().allocations == before.allocations + 1, "KV pages share one allocator allocation");
    }
    Check(stats().allocated_bytes == before.allocated_bytes, "destroying the pool releases its storage");
}

BlockManager MakeBlockPool(const GPTConfig& config, std::size_t count, Device device) {
    const auto page_bytes = 2 * kBlockSize * config.layers * config.channels * dtype_size(Dtype::kFloat32);
    return BlockManager(count * AlignBlockSize(device, page_bytes), kBlockSize, config.layers, config.channels,
                        Dtype::kFloat32, device);
}

void CheckBlockNear(const BlockManager& blocks, const float* actual, const float* expected, std::size_t tokens,
                    const char* message) {
    const auto plane_size = blocks.block_size() * blocks.kv_width();
    std::vector<float> a(tokens * blocks.kv_width()), b(a.size());
    for (int layer = 0; layer < blocks.num_layers(); ++layer) {
        const auto* src_a = actual + layer * 2 * plane_size;
        const auto* src_b = expected + layer * 2 * plane_size;
        for (std::size_t plane = 0; plane < 2; ++plane) {
            CopyBytes(a.data(), Device::kCPU, src_a + plane * plane_size, blocks.device(), a.size() * sizeof(float));
            CopyBytes(b.data(), Device::kCPU, src_b + plane * plane_size, blocks.device(), b.size() * sizeof(float));
            for (std::size_t i = 0; i < a.size(); ++i) Check(std::abs(a[i] - b[i]) <= 2e-6f, message);
        }
    }
}

void CheckConfig(const std::filesystem::path& path) {
    const auto root = ReadYamlConfig(path);
    const auto model = GPTConfig::load_from_yaml(GetNode(GetNode(root, "model_spec"), "base_model"));
    const auto inference = InferenceConfig::load_from_yaml(GetNode(root, "setting"));
    Check(model.vocab_size == 2048 && model.context_length == 32 && model.channels == 48 &&
              model.heads == 4 && model.layers == 2,
          "YAML model dimensions");
    Check(inference.device == Device::kCPU && inference.max_seq_len == 1024 &&
              inference.max_batch_size == 4 && inference.max_batched_tokens == 64 && inference.max_new_token == 16,
          "YAML inference options");

    const auto setting = YAML::Load("{scheduler: {max_batch_size: 1}, generation: {max_new_token: 0}}");
    const auto defaults = InferenceConfig::load_from_yaml(setting);
    Check(defaults.max_batched_tokens == std::numeric_limits<std::size_t>::max(), "optional step token budget");
    Check(defaults.max_seq_len == 1024 && defaults.max_new_token == 0 && defaults.kv_cache_ratio == 0.9,
          "inference defaults");
    auto custom = YAML::Clone(setting);
    auto invalid_budget = YAML::Clone(setting);
    invalid_budget["scheduler"]["max_batched_tokens"] = 0;
    CheckThrows<std::invalid_argument>([&] { InferenceConfig::load_from_yaml(invalid_budget); }, "zero step token budget");
    custom["block_manager"]["block_size"] = 8;
    custom["block_manager"]["kv_cache_ratio"] = 0.75;
    const auto cache_config = InferenceConfig::load_from_yaml(custom);
    Check(cache_config.block_size == 8 && cache_config.kv_cache_ratio == 0.75, "YAML block manager options");
    for (const double invalid_ratio : {0.0, -0.25, 1.01, std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid = defaults;
        invalid.kv_cache_ratio = invalid_ratio;
        CheckThrows<std::invalid_argument>([&] { invalid.validate(); }, "invalid KV cache ratio");
    }
    custom["block_manager"]["block_size"] = 0;
    CheckThrows<std::invalid_argument>([&] { InferenceConfig::load_from_yaml(custom); }, "zero block size");
    CheckThrows<std::runtime_error>([&] { ReadYamlConfig(path.string() + ".missing"); }, "missing YAML file");
    CheckThrows<std::invalid_argument>([&] { GetNode(root, "missing"); }, "missing YAML key");
    CheckThrows<std::invalid_argument>([] { GetNode(YAML::Load("[1, 2]"), "setting"); }, "YAML parent must be a mapping");
    CheckThrows<std::invalid_argument>([&] {
        auto invalid = YAML::Clone(setting);
        invalid["scheduler"]["max_batch_size"] = 0;
        InferenceConfig::load_from_yaml(invalid);
    },
                                       "zero batch size");
    auto batch_limit = defaults;
    batch_limit.max_batch_size = std::numeric_limits<int>::max();
    batch_limit.validate();
    ++batch_limit.max_batch_size;
    CheckThrows<std::invalid_argument>([&] { batch_limit.validate(); }, "batch size above INT_MAX");
    CheckThrows<std::invalid_argument>([&] {
        auto invalid = YAML::Clone(setting);
        invalid["device"] = "gpu";
        InferenceConfig::load_from_yaml(invalid);
    },
                                       "unsupported device");
}

void CheckIncrementalForward(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, device, 7);
    auto blocks = MakeBlockPool(config, 2, device);
    CacheManager cache(blocks);
    Request request({2, 4});
    Check(request.num_generated_tokens() == 0, "prompt tokens are not generated tokens");
    request.append_token(5);
    const std::int32_t next[] = {7};
    request.append_tokens({next, 1});
    Check(request.num_generated_tokens() == 2, "single and batch appends count toward the generation budget");
    Check(request.prompt_len() == 2 && request.token_ids() == std::vector<std::int32_t>{2, 4, 5, 7}, "request history");
    const Tensor tokens = request.next_input_tokens(4, device);
    const auto full_page = blocks.allocate_block(1);
    Check(full_page.has_value(), "allocate full-forward reference page");
    const auto full_addresses = blocks.block_addresses(*full_page, 0);
    const Tensor full = model.forward(ModelInput({{tokens, 0, full_addresses, false}}));

    const auto run_step = [&](std::size_t count, bool is_decode) {
        const auto kv_len = request.num_computed_tokens();
        Check(cache.allocate(request, count), "allocate incremental cache pages");
        const ModelInput input({{request.next_input_tokens(count, device), kv_len,
                                 blocks.block_addresses(request.block_ids(), kv_len), is_decode}});
        Check(input.cu_seqlens_q().back() == static_cast<int>(count) &&
                  input.batches().front().is_prefill() == !is_decode,
              "scheduled model input");
        const Tensor logits = model.forward(input);
        CheckNear(logits, full.narrow(0, static_cast<int>(kv_len), static_cast<int>(count)),
                  "incremental logits differ from full forward");
        request.mark_tokens_computed(count);
        cache.publish(request, kv_len);
    };
    run_step(2, false);
    run_step(1, true);
    run_step(1, true);
    const auto addresses = blocks.block_addresses(request.block_ids(), request.num_computed_tokens());
    CheckBlockNear(blocks, addresses.front(), full_addresses.front(), 4,
                   "incremental K/V cache differs from full forward");
    Check(request.next_input_tokens(0).empty(), "zero scheduled tokens");
    CheckThrows<std::out_of_range>([&] { request.next_input_tokens(1); }, "request read beyond pending tokens");
    CheckThrows<std::out_of_range>([&] { request.mark_tokens_computed(1); }, "request progress beyond pending tokens");

    CheckThrows<std::invalid_argument>([&] { model.forward(ModelInput(std::vector<ModelInputItem>{})); },
                                       "empty model input");
    CheckThrows<std::invalid_argument>([&] {
        model.forward(ModelInput({{tokens.narrow(0, 0, 1), 4, addresses, true}}));
    },
                                       "history plus input exceeds model context");
    CheckThrows<std::invalid_argument>([&] {
        ModelInputItem(Tensor({1}, Dtype::kFloat32), 0, addresses, false);
    },
                                       "model input must contain Int32 token IDs");
    cache.release(request);
    blocks.release_block(full_page->front());
}

void CheckBatchDecode(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, device, 7);
    auto blocks = MakeBlockPool(config, 4, device);
    const auto pages = blocks.allocate_block(4);
    Check(pages.has_value(), "allocate batch-decode test pages");
    const auto addresses = blocks.block_addresses(*pages, 0);
    const std::int32_t a[] = {2, 4, 5};
    const std::int32_t b[] = {3, 6};
    const Tensor tokens_a(a, {3}, Dtype::kInt32, device);
    const Tensor tokens_b(b, {2}, Dtype::kInt32, device);
    const auto expected_a = model.forward(ModelInput({{tokens_a, 0, {addresses[0]}, false}}));
    const auto expected_b = model.forward(ModelInput({{tokens_b, 0, {addresses[1]}, false}}));
    model.forward(ModelInput({{tokens_a.narrow(0, 0, 2), 0, {addresses[2]}, false}}));
    model.forward(ModelInput({{tokens_b.narrow(0, 0, 1), 0, {addresses[3]}, false}}));

    const ModelInput batch({{tokens_a.narrow(0, 2, 1), 2, {addresses[2]}, true},
                            {tokens_b.narrow(0, 1, 1), 1, {addresses[3]}, true}});
    const Tensor logits = model.forward(batch);
    Check(logits.shape() == std::vector<int>{2, config.vocab_size}, "packed batch decode logits shape");
    CheckNear(logits[0], expected_a[2], "batch decode first sequence");
    CheckNear(logits[1], expected_b[1], "batch decode second sequence");
    CheckBlockNear(blocks, addresses[2], addresses[0], 3, "batch decode first K/V cache");
    CheckBlockNear(blocks, addresses[3], addresses[1], 2, "batch decode second K/V cache");
    for (BlockId page : *pages) blocks.release_block(page);
}

void CheckPagedBatchForward(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 8, 8, 2, 2};
    GPT model(config, device, 7);
    auto blocks = MakeBlockPool(config, 3, device);
    CacheManager cache(blocks);

    Request prefill({2, 4, 5, 7, 3, 6, 8, 10}, 1);
    Request decode({2, 4, 5, 7}, 2);
    decode.append_token(9);

    const auto reference_pages = blocks.allocate_block(2);
    Check(reference_pages.has_value(), "allocate one-shot reference pages");
    const auto reference_addresses = blocks.block_addresses(*reference_pages, 0);
    const auto full_forward = [&](const Request& request) {
        const Tensor ids = request.next_input_tokens(request.token_ids().size(), device);
        return model.forward(ModelInput({{ids, 0, reference_addresses, false}}));
    };
    const auto expected_prefill = full_forward(prefill).narrow(0, 4, 4);
    const auto expected_decode = full_forward(decode).narrow(0, 4, 1);
    for (BlockId page : *reference_pages) blocks.release_block(page);

    Check(cache.allocate(decode, 4), "allocate shared prefix page");
    model.forward(ModelInput({{decode.next_input_tokens(4, device), 0,
                               blocks.block_addresses(decode.block_ids(), 0), false}}));
    decode.mark_tokens_computed(4);
    cache.publish(decode, 0);
    Check(cache.allocate(decode, 1), "allocate the decode write page");

    Scheduler scheduler(blocks);
    scheduler.add_request(std::move(prefill));
    const auto prefill_input = scheduler.schedule();
    Check(prefill_input.batches().size() == 1, "scheduler returns a model input item");
    const auto& item = prefill_input.batches().front();
    const auto decode_addresses = blocks.block_addresses(decode.block_ids(), 4);
    Check(item.kv_len() == 4 && item.block_addresses().size() == 2, "prefill uses the cached prefix");
    Check(item.block_addresses()[0] == decode_addresses[0] && item.block_addresses()[1] != decode_addresses[1],
          "requests share their read page but not their write pages");

    const ModelInput input({item, {decode.next_input_tokens(1, device), 4, decode_addresses, true}});
    Check(input.cu_seqlens_q() == std::vector<int>{0, 4, 5}, "ragged query boundaries");
    const auto logits = model.forward(input);
    CheckNear(logits.narrow(0, 0, 4), expected_prefill, "paged prefill differs from one-shot forward");
    CheckNear(logits.narrow(0, 4, 1), expected_decode, "paged decode differs from one-shot forward");
    cache.release(decode);
}

void CheckPagedBackward(Device device) {
    const GPTConfig config{16, 8, 4, 2, 1};
    auto blocks = MakeBlockPool(config, 3, device);
    const auto first_pages = blocks.allocate_block(2).value();
    const auto second_pages = blocks.allocate_block(1).value();
    const auto first_addresses = blocks.block_addresses(first_pages, 0);
    const auto second_addresses = blocks.block_addresses(second_pages, 0);
    const auto matrix = [device](int rows, int seed) {
        std::vector<float> values(rows * 4);
        for (int i = 0; i < rows * 4; ++i) values[i] = ((i * seed + 3) % 17 - 8) * 0.125f;
        return Tensor(values.data(), {rows, 4}, Dtype::kFloat32, device);
    };

    const Tensor prefix_k = matrix(5, 3);
    const Tensor prefix_v = matrix(5, 5);
    const ModelInput prefix({{Tensor({5}, Dtype::kInt32, device), 0, first_addresses, false}});
    paged_causal_attention(prefix_k, prefix_k, prefix_v, 2, prefix, 0);
    const ModelInput input({{Tensor({2}, Dtype::kInt32, device), 5, first_addresses, true},
                            {Tensor({3}, Dtype::kInt32, device), 0, second_addresses, false}});
    const auto& queries = input.block_queries();
    Check(queries.size() == 5 && input.block_addresses().size() == 3, "packed block table size");
    for (std::size_t row = 0; row < queries.size(); ++row) {
        Check(queries[row].block_start == (row < 2 ? 0u : 2u) &&
                  queries[row].position == (row < 2 ? 5 + row : row - 2),
              "packed block query mapping");
    }
    Tensor q = matrix(5, 7), k = matrix(5, 11), v = matrix(5, 13);
    CheckThrows<std::invalid_argument>([&] {
        paged_causal_attention(q, k.narrow(1, 0, 3), v.narrow(1, 0, 3), 2, input, 0);
    },
                                       "KV channels must contain whole heads");
    CheckThrows<std::invalid_argument>([&] {
        paged_causal_attention(q, k, Tensor(v.shape(), Dtype::kInt32, device), 2, input, 0);
    },
                                       "V must match the attention dtype");
    Tensor q_ref = q.clone(), k_ref = k.clone(), v_ref = v.clone();
    for (auto* tensor : {&q, &k, &v, &q_ref, &k_ref, &v_ref}) tensor->requires_grad_(true);
    const auto& offsets = input.cu_seqlens_q();
    const Tensor output = paged_causal_attention(packed_rope(q, 2, offsets, {5, 0}),
                                                 packed_rope(k, 2, offsets, {5, 0}), v, 2, input, 0);

    // 原物理页可以被覆盖，反向应使用前向读过的历史 KV。
    paged_causal_attention(prefix_k, prefix_v, prefix_k, 2, prefix, 0);
    const Tensor upstream = matrix(5, 9);
    RunBackward(output, upstream);

    AttentionCache first_cache{Tensor({7, 4}, Dtype::kFloat32, device),
                               Tensor({7, 4}, Dtype::kFloat32, device), 5};
    first_cache.k.narrow(0, 0, 5).copy_(prefix_k);
    first_cache.v.narrow(0, 0, 5).copy_(prefix_v);
    AttentionCache second_cache{Tensor({3, 4}, Dtype::kFloat32, device),
                                Tensor({3, 4}, Dtype::kFloat32, device), 0};
    const Tensor first = causal_attention(rope(q_ref.narrow(0, 0, 2), 2, 10000.0f, 5),
                                          rope(k_ref.narrow(0, 0, 2), 2, 10000.0f, 5),
                                          v_ref.narrow(0, 0, 2), 2, first_cache);
    const Tensor second = causal_attention(rope(q_ref.narrow(0, 2, 3), 2), rope(k_ref.narrow(0, 2, 3), 2),
                                           v_ref.narrow(0, 2, 3), 2, second_cache);
    CheckNear(output.narrow(0, 0, 2), first, "paged forward with history", 2e-5f);
    CheckNear(output.narrow(0, 2, 3), second, "paged forward without history", 2e-5f);
    RunBackward(first, upstream.narrow(0, 0, 2));
    RunBackward(second, upstream.narrow(0, 2, 3));
    CheckNear(q.grad(), q_ref.grad(), "paged Q gradient including packed RoPE", 2e-5f);
    CheckNear(k.grad(), k_ref.grad(), "paged K gradient including packed RoPE", 2e-5f);
    CheckNear(v.grad(), v_ref.grad(), "paged V gradient", 2e-5f);
}

void CheckPagedGPTBackward(Device device) {
    const GPTConfig config{16, 8, 4, 2, 1};
    GPT model(config, device, 7);
    auto blocks = MakeBlockPool(config, 2, device);
    const auto a = blocks.allocate_block(1).value();
    const auto b = blocks.allocate_block(1).value();
    const std::int32_t first[] = {2, 3};
    const std::int32_t second[] = {4, 5, 6};
    const ModelInput input({{Tensor(first, {2}, Dtype::kInt32, device), 0, blocks.block_addresses(a, 0), false},
                            {Tensor(second, {3}, Dtype::kInt32, device), 0, blocks.block_addresses(b, 0), false}});
    model.forward(input).sum().backward();
    int attention_weights = 0;
    for (const auto& [name, parameter] : model.named_parameters()) {
        if (name == "decoder_0.q.weight" || name == "decoder_0.k.weight" || name == "decoder_0.v.weight") {
            Check(parameter.has_grad(), "GPT backward reaches the attention projection weight");
            ++attention_weights;
        }
    }
    Check(attention_weights == 3, "all three attention projection weights are registered");
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        Check(argc == 2 || argc == 3, "expected path to GPT YAML config and optional CUDA device");
        Device device = Device::kCPU;
#ifdef ENABLE_CUDA
        if (argc == 3) {
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                (status == cudaSuccess && count == 0)) return 77;
            Check(status == cudaSuccess, "cudaGetDeviceCount failed");
            device = Device::kCUDA;
        }
#endif
        CheckConfig(argv[1]);
        CheckProfileMemoryPeak(device);
        CheckBlockPoolStorage(device);
        CheckIncrementalForward(device);
        CheckBatchDecode(device);
        CheckPagedBatchForward(device);
        CheckPagedBackward(device);
        CheckPagedGPTBackward(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
