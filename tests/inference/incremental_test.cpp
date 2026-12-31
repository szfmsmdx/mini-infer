#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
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
#include "mini_infer/nn/models/llama.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "core/runtime/memory.h"
#include "inference/buffer_manager.h"
#include "inference/cache_manager.h"
#include "inference/request.h"
#include "inference/scheduler.h"
#include "../models/weight_init_fixture.h"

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

void CheckBufferManager(Device device) {
    const auto stats = [device] { return device == Device::kCPU ? GetCPUMemoryStats() : GetCUDAMemoryStats(); };
    BufferManager manager(device);
    Check(manager.get_buffer_memory_used() == 0, "new buffer manager must be empty");

    auto first = manager.create_buffer("attn.k", {8, 4}, Dtype::kFloat32);
    Check(first.device() == device && first.size(0) == 8 && first.size(1) == 4, "registered buffer layout");
    const auto allocations = stats().allocations;
    const auto shared = manager.create_buffer("attn.k", {8, 4}, Dtype::kFloat32);
    Check(stats().allocations == allocations, "reusing a buffer must not request another allocation");
    Check(first.shares_storage(shared) && first.data_ptr() == shared.data_ptr(), "same name must reuse storage");
    const auto version = shared.version();
    first.zero_();
    Check(shared.version() == version + 1, "buffer views share the write version");
    Check(manager.get_buffer_memory_used() == first.nbytes(), "count a shared buffer once");

    CheckThrows<std::invalid_argument>([&] { manager.create_buffer("attn.v", {0, 4}, Dtype::kFloat32); },
                                       "invalid dimensions must not register a buffer");
    const auto other = manager.create_buffer("attn.v", {8, 4}, Dtype::kFloat32);
    Check(!shared.shares_storage(other), "equal shapes with different names need independent storage");
    CheckThrows<std::invalid_argument>([&] { manager.create_buffer("attn.k", {4, 8}, Dtype::kFloat32); },
                                       "same byte count does not allow changing the registered shape");
    CheckThrows<std::invalid_argument>([&] { manager.create_buffer("attn.k", {8, 4}, Dtype::kBFloat16); },
                                       "same name cannot change dtype");

    first.to_(Dtype::kBFloat16);
    const auto original = manager.create_buffer("attn.k", {8, 4}, Dtype::kFloat32);
    Check(original.shares_storage(shared) && original.dtype() == Dtype::kFloat32,
          "converting a returned tensor must preserve the registered buffer");
    Check(manager.get_buffer_memory_used() == shared.nbytes() + other.nbytes(), "buffer byte count after reuse");
}

void CheckLastTokenRows(Device device) {
    struct TestModel : CausalLM {
        using CausalLM::last_token_rows;
    };
    const auto ids = full({5}, 1, Dtype::kInt32, device);
    const ModelInput batch({{2, 0, {}, false}, {3, 0, {}, false}}, ids);
    const float values[] = {1, 2, 3, 4, 5};
    Tensor packed(values, {5, 1}, Dtype::kFloat32, device);
    packed.requires_grad_(true);
    auto buffer = full({3, 1}, -1.0f, Dtype::kFloat32, device);
    const auto version = buffer.version();
    CheckThrows<std::invalid_argument>([&] { TestModel::last_token_rows(packed, batch, &buffer); },
                                       "training must reject a last-row buffer");
    TestModel::last_token_rows(packed, batch).sum().backward();
    const float gradient[] = {0, 1, 0, 0, 1};
    CheckNear(packed.grad(), Tensor(gradient, {5, 1}, Dtype::kFloat32), "only last rows receive gradients", 0);

    NoGradGuard guard;
    auto alias = packed.detach();
    auto undersized = buffer.narrow(0, 0, 1);
    CheckThrows<std::invalid_argument>([&] { TestModel::last_token_rows(packed, batch, &alias); },
                                       "last rows must not overwrite packed input");
    CheckThrows<std::invalid_argument>([&] { TestModel::last_token_rows(packed, batch, &undersized); },
                                       "last rows require space for the entire batch");
    Check(buffer.version() == version, "rejected calls must not write to the buffer");

    const auto rows = TestModel::last_token_rows(packed, batch, &buffer);
    Check(rows.shares_storage(buffer) && rows.size(0) == 2, "only return the active rows");
    const float expected[] = {2, 5, -1};
    CheckNear(buffer, Tensor(expected, {3, 1}, Dtype::kFloat32), "preserve unused last-row capacity", 0);

    const auto after_gather = buffer.version();
    const ModelInput single({{3, 0, {}, false}}, ids.narrow(0, 0, 3));
    const auto last = TestModel::last_token_rows(packed.narrow(0, 0, 3), single, &buffer);
    Check(last.shares_storage(packed) && last.data_ptr() == packed[2].data_ptr(), "borrow a single last row");
    const ModelInput decode({{1, 2, {}, true}, {1, 3, {}, true}}, ids.narrow(0, 0, 2));
    const auto all = TestModel::last_token_rows(packed.narrow(0, 0, 2), decode, &buffer);
    Check(all.shares_storage(packed) && all.size(0) == 2 && buffer.version() == after_gather,
          "single-request and decode paths must leave the buffer untouched");
}

void CheckLlamaBuffers(Device device, Dtype dtype, int head_dim) {
    LlamaConfig config;
    config.dtype = dtype;
    config.vocab_size = 32;
    config.context_length = 8;
    config.channels = head_dim == 64 ? 128 : 64;
    config.heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = head_dim; // 同时覆盖 attention 与 residual 可以复用和宽度不同的情况。
    config.intermediate_size = 96;
    config.layers = 3;
    config.tie_word_embeddings = dtype == Dtype::kBFloat16;
    Llama model(config, device);
    InitializeLlama(model);
    BlockManagerConfig pool;
    pool.block_size = kBlockSize;
    pool.device = device;
    pool.num_layers = config.layers;
    pool.kv_width = config.kv_width();
    pool.kv_cache_dtype = head_dim == 64 ? dtype : Dtype::kFloat32;
    pool.budget_bytes = 6 * pool.block_stride_bytes();
    BlockManager blocks(pool);
    const auto row_bytes = pool.kv_width * dtype_size(pool.kv_cache_dtype);
    const auto plane_bytes = kBlockSize * row_bytes;
    const auto page_bytes = 2 * pool.num_layers * plane_bytes;
    const std::int32_t tokens[] = {2, 7, 3, 4, 9, 6};
    const Tensor ids(tokens, {6}, Dtype::kInt32, device);
    // 两条路径各用三页，填入不同的哨兵，避免旧 KV 掩盖漏写。
    const auto make_inputs = [&](std::byte sentinel) {
        const std::vector<std::byte> initial(page_bytes, sentinel);
        const auto page = [&] {
            auto table = blocks.block_table(blocks.allocate_block(1).value(), 0);
            CopyBytes(table.addresses.front(), device, initial.data(), Device::kCPU, page_bytes);
            return table;
        };
        const auto a = page(), b = page(), c = page();
        return std::array<ModelInput, 3>{
            ModelInput({{2, 0, a, false}, {3, 0, b, false}}, ids.narrow(0, 0, 5)),
            ModelInput({{1, 2, a, true}, {2, 0, c, false}}, ids.narrow(0, 2, 3)),
            ModelInput({{1, 3, a, true}}, ids.narrow(0, 3, 1))};
    };
    constexpr std::byte ordinary_marker{0x5a}, buffered_marker{0xa5};
    const auto [ordinary_prefill, ordinary_mixed, ordinary_decode] = make_inputs(ordinary_marker);
    const auto [prefill, mixed, decode] = make_inputs(buffered_marker);
    const auto snapshot_kv = [&](const ModelInput& input, std::byte sentinel) {
        std::vector<std::byte> valid, page(page_bytes);
        for (const auto& item : input.batches()) {
            CopyBytes(page.data(), Device::kCPU, item.block_addresses().front(), device, page_bytes);
            const auto used = (item.kv_len() + item.num_input_tokens()) * row_bytes;
            Check(used <= plane_bytes, "KV snapshot expects one page per sequence");
            // 每层的 K 和 V 各有 kBlockSize 行。保存有效行，检查页尾仍为初始值。
            for (auto start = page.begin(); start != page.end(); start += plane_bytes) {
                valid.insert(valid.end(), start, start + used);
                Check(std::all_of(start + used, start + plane_bytes, [sentinel](std::byte b) { return b == sentinel; }),
                      "Llama wrote beyond the active KV rows");
            }
        }
        return valid;
    };
    const auto allocations = [device] {
        return (device == Device::kCPU ? GetCPUMemoryStats() : GetCUDAMemoryStats()).allocations;
    };
    BufferManager buffers(device);
    {
        NoGradGuard guard;
        Tensor logits({2, config.vocab_size}, Dtype::kFloat32, device);
        const auto run = [&](const ModelInput& input) {
            auto out = logits.narrow(0, 0, static_cast<int>(input.batches().size()));
            return model.forward(input, true, &out);
        };
        struct ForwardResult {
            Tensor logits;
            std::size_t allocations;
            std::vector<std::byte> kv;
        };
        const auto measure = [&](const ModelInput& input, std::byte sentinel) {
            // 在计数前上传位置和页表，不提前写入复用路径的 KV。
            input.position_ids(device);
            input.block_tables(device);
            const auto before = allocations();
            const auto output = run(input);
            const auto count = allocations() - before;
            return ForwardResult{output.clone(), count, snapshot_kv(input, sentinel)};
        };
        const auto full = model.forward(ordinary_prefill, false);
        const auto prefill_ref = measure(ordinary_prefill, ordinary_marker);
        const auto mixed_ref = measure(ordinary_mixed, ordinary_marker);
        const auto decode_ref = measure(ordinary_decode, ordinary_marker);

        model.prepare_buffers(buffers, 5);
        const auto bytes = buffers.get_buffer_memory_used();
        const auto key = buffers.create_buffer("attn.k", {5, config.kv_width()}, dtype);
        const auto version = key.version();
        const auto compare = [&](const ModelInput& input, const ForwardResult& reference, const char* phase) {
            const auto actual = measure(input, buffered_marker);
            CheckNear(actual.logits, reference.logits, "buffered Llama logits differ from ordinary forward", 0);
            Check(actual.kv == reference.kv, "buffered Llama KV differs from ordinary forward");
            // 每层至少省下 Q/K/V、两次归一化、两个残差和 attention 输出的分配。
            Check(actual.allocations + 8u * config.layers <= reference.allocations,
                  "Llama must remove per-layer activation allocations");
            std::cout << dtype_name(dtype) << " head_dim=" << head_dim << ' ' << phase
                      << " pool allocations " << reference.allocations << " -> " << actual.allocations << '\n';
        };
        compare(prefill, prefill_ref, "prefill");
        Check(key.version() == version + 2u * config.layers, "each layer projects and rotates the same K storage");
        compare(mixed, mixed_ref, "mixed");
        compare(decode, decode_ref, "decode");
        const auto retained = model.forward(prefill, false);
        run(mixed);
        CheckNear(retained.to(Dtype::kFloat32), full.to(Dtype::kFloat32), "owned logits survive reuse", 0);
        const ModelInput oversized({{3, 0, prefill.batches()[0].block_table(), false},
                                    {3, 0, prefill.batches()[1].block_table(), false}},
                                   ids);
        const auto before_rejection = key.version();
        CheckThrows<std::length_error>([&] { run(oversized); }, "buffer overflow must fail before writing");
        Check(key.version() == before_rejection && buffers.get_buffer_memory_used() == bytes,
              "oversized input must not write or resize buffers");
    }
    // 已绑定缓冲区的模型仍须用普通路径保存反向所需的激活。
    const auto key = buffers.create_buffer("attn.k", {5, config.kv_width()}, dtype);
    const auto version = key.version();
    model.forward(prefill, false).sum().backward();
    Check(key.version() == version && model.parameters().front().has_grad(), "Llama training must bypass buffers");
    if (dtype == Dtype::kBFloat16 && pool.kv_cache_dtype == Dtype::kFloat32) {
        NoGradGuard guard;
        model.to_(Dtype::kFloat32);
        const auto converted = model.forward(prefill, true);
        Check(converted.dtype() == Dtype::kFloat32 && key.version() == version,
              "model conversion must bypass buffers of the old dtype");
    }
}

void CheckBlockPoolStorage(Device device) {
    const auto stats = [device] { return device == Device::kCPU ? GetCPUMemoryStats() : GetCUDAMemoryStats(); };
    const auto before = stats();
    {
        // 每页 64 字节；CUDA 页起点按 256 字节对齐。
        BlockManagerConfig block_manager_config;
        block_manager_config.block_size = kBlockSize;
        block_manager_config.budget_bytes = 512;
        block_manager_config.num_layers = 1;
        block_manager_config.kv_width = 2;
        block_manager_config.device = device;
        BlockManager blocks(block_manager_config);
        const std::size_t stride = device == Device::kCPU ? 64 : 256;
        Check(blocks.num_blocks() == 512 / stride, "profile budget includes block alignment");
        const auto ids = blocks.allocate_block(blocks.num_blocks()).value();
        const auto addresses = blocks.block_table(ids, 0).addresses;
        const auto base = reinterpret_cast<std::uintptr_t>(addresses.front());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            Check(reinterpret_cast<std::uintptr_t>(addresses[i]) == base + ids[i] * stride, "KV page address by block ID");
        }
        Check(stats().allocations == before.allocations + 1, "KV pages share one allocator allocation");
    }
    // 同一份预算在两种设备上都能放一页 FP32，或两页半精度 KV。
    BlockManagerConfig pool;
    pool.block_size = kBlockSize;
    pool.num_layers = 1;
    pool.kv_width = 16;
    pool.device = device;
    pool.budget_bytes = 512;
    Check(BlockManager(pool).num_blocks() == 1, "one FP32 page");
    for (const auto dtype : {Dtype::kFloat16, Dtype::kBFloat16}) {
        pool.kv_cache_dtype = dtype;
        BlockManager blocks(pool);
        Check(blocks.num_blocks() == 2, "two half-precision pages");
        const auto table = blocks.block_table(blocks.allocate_block(2).value(), 0);
        Check(table.dtype == dtype && table.addresses[1] == static_cast<std::byte*>(table.addresses[0]) + 256,
              "KV page table preserves dtype and stride");
    }
    pool.kv_cache_dtype = Dtype::kInt8;
    CheckThrows<std::invalid_argument>([&] { BlockManager blocks(pool); }, "integer KV block dtype");
    Check(stats().allocated_bytes == before.allocated_bytes, "destroying the pool releases its storage");
}

BlockManagerConfig MakeBlockManagerConfig(const GPTConfig& config, std::size_t count, Device device,
                                          Dtype cache_dtype = Dtype::kFloat32) {
    BlockManagerConfig blocks;
    blocks.block_size = kBlockSize;
    blocks.num_layers = config.layers;
    blocks.kv_width = config.channels;
    blocks.device = device;
    blocks.kv_cache_dtype = cache_dtype;
    blocks.budget_bytes = count * blocks.block_stride_bytes();
    return blocks;
}

void CheckBlockNear(const BlockManagerConfig& config, const void* actual, const void* expected, std::size_t tokens,
                    const char* message) {
    const auto plane_size = config.block_size * config.kv_width;
    std::vector<float> a(tokens * config.kv_width), b(a.size());
    for (int layer = 0; layer < config.num_layers; ++layer) {
        const auto* src_a = static_cast<const float*>(actual) + layer * 2 * plane_size;
        const auto* src_b = static_cast<const float*>(expected) + layer * 2 * plane_size;
        for (std::size_t plane = 0; plane < 2; ++plane) {
            CopyBytes(a.data(), Device::kCPU, src_a + plane * plane_size, config.device, a.size() * sizeof(float));
            CopyBytes(b.data(), Device::kCPU, src_b + plane * plane_size, config.device, b.size() * sizeof(float));
            for (std::size_t i = 0; i < a.size(); ++i) Check(std::abs(a[i] - b[i]) <= 2e-6f, message);
        }
    }
}

void CheckConfig(const std::filesystem::path& path) {
    const auto root = ReadYamlConfig(path);
    const auto inference_config = LoadInferenceConfig(GetNode(root, "setting"));
    Check(inference_config.device == Device::kCPU && inference_config.max_new_token == 16 && !inference_config.ignore_eos &&
              inference_config.scheduler_config.max_batch_size == 4 && inference_config.scheduler_config.max_batched_tokens == 64 &&
              inference_config.scheduler_config.chunk_size == 13 && inference_config.cache_config.block_size == 8 &&
              inference_config.cache_config.kv_cache_ratio == 0.25,
          "YAML inference options");
    Check(inference_config.resolve_max_input_tokens(128) == 4 * 13, "prefill chunks cap each request");

    const auto setting = YAML::Load("{scheduler: {max_batch_size: 1}}");
    const auto defaults = LoadInferenceConfig(setting);
    Check(!defaults.runtime_config.num_threads && defaults.runtime_config.seed == 1337, "runtime defaults");
    Check(!defaults.load_config.weight_packing, "weight packing is opt-in");
    Check(defaults.scheduler_config.max_batched_tokens == std::numeric_limits<std::size_t>::max(), "optional step token budget");
    Check(defaults.scheduler_config.chunk_size == 0, "prefill chunking defaults to off");
    Check(defaults.max_seq_len == std::numeric_limits<std::size_t>::max() && defaults.max_new_token == 0 &&
              defaults.cache_config.block_size == 16 && defaults.cache_config.kv_cache_ratio == 0.9,
          "inference defaults");
    Check(defaults.resolve_max_input_tokens(128) == 128, "unlimited budget uses model context length");
    CheckThrows<std::invalid_argument>([&] { defaults.resolve_max_input_tokens(-1); }, "negative context length");
    auto custom = YAML::Clone(setting);
    custom["runtime"] = YAML::Load("{seed: 0, num_threads: 1}");
    const auto runtime = LoadInferenceConfig(custom).runtime_config;
    Check(runtime.seed == 0 && runtime.num_threads == 1, "runtime overrides");
    custom["runtime"]["num_threads"] = 0;
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(custom); }, "zero thread count");
    custom["runtime"] = true;
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(custom); }, "runtime must be a mapping");
    custom.remove("runtime");
    custom["load"]["weight_packing"] = true;
    Check(LoadInferenceConfig(custom).load_config.weight_packing, "enable weight packing");
    custom["load"]["weight_packing"] = false;
    Check(!LoadInferenceConfig(custom).load_config.weight_packing, "disable weight packing");
    custom["load"] = true;
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(custom); }, "load must be a mapping");
    custom.remove("load");
    custom["scheduler"]["chunk_size"] = 0;
    Check(LoadInferenceConfig(custom).scheduler_config.chunk_size == 0, "zero disables prefill chunking");
    custom["max_seq_len"] = 32;
    Check(LoadInferenceConfig(custom).max_seq_len == 32, "engine sequence length cap");
    custom["generation"]["ignore_eos"] = true;
    const auto ignore = LoadInferenceConfig(custom);
    Check(ignore.ignore_eos && ignore.max_new_token == 0, "ignore_eos does not require a default length");
    auto invalid_budget = YAML::Clone(setting);
    invalid_budget["scheduler"]["max_batched_tokens"] = 0;
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(invalid_budget); }, "zero step token budget");
    auto invalid_chunk = YAML::Clone(setting);
    invalid_chunk["scheduler"]["chunk_size"] = -1;
    CheckThrows<YAML::BadConversion>([&] { LoadInferenceConfig(invalid_chunk); }, "negative prefill chunk size");
    custom["scheduler"]["block_manager"]["block_size"] = 8;
    custom["scheduler"]["block_manager"]["kv_cache_ratio"] = 0.75;
    const auto custom_config = LoadInferenceConfig(custom);
    Check(custom_config.resolve_max_input_tokens(128) == 32, "sequence length caps input tokens");
    Check(custom_config.cache_config.block_size == 8 && custom_config.cache_config.kv_cache_ratio == 0.75,
          "cache options");
    for (const double invalid_ratio : {0.0, -0.25, 1.01, std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid = defaults;
        invalid.cache_config.kv_cache_ratio = invalid_ratio;
        CheckThrows<std::invalid_argument>([&] { invalid.validate(); }, "invalid KV cache ratio");
    }
    auto invalid_cache = defaults.cache_config;
    invalid_cache.kv_cache_dtype = Dtype::kInt32;
    CheckThrows<std::invalid_argument>([&] { invalid_cache.validate(); }, "integer KV cache dtype");
    auto dtype = custom["scheduler"]["block_manager"]["kv_cache_dtype"];
    GPTConfig model{16, 32, 128, 2, 2};
    model.dtype = Dtype::kBFloat16;
    const BlockManagerConfig implicit(defaults, model, 0);
    Check(implicit.kv_cache_dtype == model.dtype, "missing KV dtype follows model");
    dtype = "auto";
    const BlockManagerConfig automatic(LoadInferenceConfig(custom), model, 0);
    Check(automatic.kv_cache_dtype == model.dtype, "auto KV dtype follows model");
    dtype = "float32";
    const BlockManagerConfig wide(LoadInferenceConfig(custom), model, 0);
    Check(wide.kv_cache_dtype == Dtype::kFloat32 && wide.block_stride_bytes() == 2 * automatic.block_stride_bytes(),
          "explicit FP32 overrides BF16 and doubles the aligned KV stride");
    dtype = "bfloat16";
    Check(LoadInferenceConfig(custom).cache_config.kv_cache_dtype == model.dtype, "explicit BF16 KV");
    dtype = "float16";
    const auto fp16 = LoadInferenceConfig(custom);
    Check(fp16.cache_config.kv_cache_dtype == Dtype::kFloat16, "explicit FP16 KV");
    CheckThrows<std::invalid_argument>([&] { BlockManagerConfig(fp16, model, 0); }, "incompatible KV dtype");
    dtype = "nvfp4";
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(custom); }, "unimplemented KV format");
    dtype = "auto";
    custom["scheduler"]["block_manager"]["block_size"] = 0;
    CheckThrows<std::invalid_argument>([&] { LoadInferenceConfig(custom); }, "zero block size");
    CheckThrows<std::runtime_error>([&] { ReadYamlConfig(path.string() + ".missing"); }, "missing YAML file");
    CheckThrows<std::invalid_argument>([&] { GetNode(root, "missing"); }, "missing YAML key");
    CheckThrows<std::invalid_argument>([] { GetNode(YAML::Load("[1, 2]"), "setting"); }, "YAML parent must be a mapping");
    CheckThrows<std::invalid_argument>([&] {
        auto invalid = YAML::Clone(setting);
        invalid["scheduler"]["max_batch_size"] = 0;
        LoadInferenceConfig(invalid);
    },
                                       "zero batch size");
    auto batch_limit = defaults;
    batch_limit.scheduler_config.max_batch_size = std::numeric_limits<int>::max();
    batch_limit.validate();
    CheckThrows<std::length_error>([&] { batch_limit.resolve_max_input_tokens(2); }, "input tokens above INT_MAX");
    batch_limit.scheduler_config.max_batched_tokens = 64;
    Check(batch_limit.resolve_max_input_tokens(2) == 64, "apply step budget before checking the token range");
    ++batch_limit.scheduler_config.max_batch_size;
    CheckThrows<std::invalid_argument>([&] { batch_limit.validate(); }, "batch size above INT_MAX");
    CheckThrows<std::invalid_argument>([&] {
        auto invalid = YAML::Clone(setting);
        invalid["device"] = "gpu";
        LoadInferenceConfig(invalid);
    },
                                       "unsupported device");
}

void CheckIncrementalForward(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, device);
    InitializeGPT(model, 7);
    const auto block_manager_config = MakeBlockManagerConfig(config, 2, device);
    CacheManager cache(block_manager_config);
    const auto& blocks = cache.block_manager();
    Request request({2, 4});
    Check(request.num_generated_tokens() == 0, "prompt tokens are not generated tokens");
    request.append_token(5);
    request.append_token(7);
    Check(request.num_generated_tokens() == 2, "appended tokens count toward the generation budget");
    Check(request.token_ids() == std::vector<std::int32_t>{2, 4, 5, 7}, "request history");
    const Tensor tokens(request.token_ids().data(), {4}, Dtype::kInt32, device);
    Request reference(request.token_ids());
    Check(cache.allocate(reference, 4), "allocate full-forward reference page");
    const auto full_table = blocks.block_table(reference.block_ids(), 0);
    const Tensor full = model.forward(ModelInput({{tokens.numel(), 0, full_table, false}}, tokens), false);

    const auto run_step = [&](std::size_t count, bool is_decode) {
        const auto kv_len = request.num_computed_tokens();
        Check(cache.allocate(request, count), "allocate incremental cache pages");
        Tensor ids({static_cast<int>(count)}, Dtype::kInt32);
        auto* dst = static_cast<std::int32_t*>(ids.data_ptr());
        Check(request.copy_input_tokens(dst, kv_len, count) == dst + count, "next token write position");
        const ModelInput input({{count, kv_len, blocks.block_table(request.block_ids(), kv_len), is_decode}}, ids);
        Check(input.cu_seqlens_q().back() == static_cast<int>(count) &&
                  input.batches().front().is_prefill() == !is_decode,
              "scheduled model input");
        const Tensor logits = model.forward(input, false);
        CheckNear(logits, full.narrow(0, static_cast<int>(kv_len), static_cast<int>(count)),
                  "incremental logits differ from full forward");
        cache.commit(request, kv_len, count);
    };
    run_step(2, false);
    run_step(1, true);
    run_step(1, true);
    const auto table = blocks.block_table(request.block_ids(), request.num_computed_tokens());
    CheckBlockNear(block_manager_config, table.addresses.front(), full_table.addresses.front(), 4,
                   "incremental K/V cache differs from full forward");
    std::int32_t token = 0;
    Check(request.copy_input_tokens(&token, 4, 0) == &token, "zero scheduled tokens");
    CheckThrows<std::out_of_range>([&] { request.copy_input_tokens(&token, 5, 0); }, "request start beyond the sequence");
    CheckThrows<std::out_of_range>([&] { request.copy_input_tokens(&token, 4, 1); }, "request read beyond pending tokens");
    CheckThrows<std::out_of_range>([&] { cache.commit(request, 4, 1); }, "request progress beyond pending tokens");

    CheckThrows<std::invalid_argument>([&] { model.forward(ModelInput({}, {}), false); },
                                       "empty model input");
    CheckThrows<std::invalid_argument>([&] {
        model.forward(ModelInput({{1, 4, table, true}}, tokens.narrow(0, 0, 1)), false);
    },
                                       "history plus input exceeds model context");
    CheckThrows<std::invalid_argument>([&] {
        ModelInput({{1, 0, table, false}}, Tensor({1}, Dtype::kFloat32));
    },
                                       "model input must contain Int32 token IDs");
    cache.release(request);
    cache.release(reference);
}

void CheckBatchDecode(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, device);
    InitializeGPT(model, 7);
    const auto block_manager_config = MakeBlockManagerConfig(config, 4, device);
    BlockManager blocks(block_manager_config);
    const auto pages = blocks.allocate_block(4);
    Check(pages.has_value(), "allocate batch-decode test pages");
    const auto table = blocks.block_table(*pages, 0);
    const auto& addresses = table.addresses;
    const auto page = [&](std::size_t i) { return KVBlockTable{table.dtype, {addresses[i]}, table.device}; };
    const std::int32_t a[] = {2, 4, 5};
    const std::int32_t b[] = {3, 6};
    const Tensor tokens_a(a, {3}, Dtype::kInt32, device);
    const Tensor tokens_b(b, {2}, Dtype::kInt32, device);
    const auto expected_a = model.forward(ModelInput({{3, 0, page(0), false}}, tokens_a), false);
    const auto expected_b = model.forward(ModelInput({{2, 0, page(1), false}}, tokens_b), false);
    model.forward(ModelInput({{2, 0, page(2), false}}, tokens_a.narrow(0, 0, 2)), false);
    model.forward(ModelInput({{1, 0, page(3), false}}, tokens_b.narrow(0, 0, 1)), false);

    const std::int32_t decode_ids[] = {a[2], b[1]};
    const ModelInput batch({{1, 2, page(2), true}, {1, 1, page(3), true}}, Tensor(decode_ids, {2}, Dtype::kInt32, device));
    const Tensor logits = model.forward(batch, false);
    Check(logits.shape() == std::vector<int>{2, config.vocab_size}, "packed batch decode logits shape");
    CheckNear(logits[0], expected_a[2], "batch decode first sequence");
    CheckNear(logits[1], expected_b[1], "batch decode second sequence");
    CheckBlockNear(block_manager_config, addresses[2], addresses[0], 3, "batch decode first K/V cache");
    CheckBlockNear(block_manager_config, addresses[3], addresses[1], 2, "batch decode second K/V cache");
    for (BlockId page : *pages) blocks.release_block(page);
}

void CheckPackedIds(Device device) {
    struct TestModel : GPT {
        using CausalLM::prepare_input_ids;
        using GPT::GPT;
    };
    const TestModel model(GPTConfig{16, 5, 8, 2, 1}, device);
    const std::int32_t tokens[] = {2, 3, 5, 7, 9, 11};
    const Tensor ids(tokens, {6}, Dtype::kInt32, device);
    const ModelInput input({{3, 0, {}, false}, {3, 2, {}, false}}, ids);
    Check(input.input_ids().shares_storage(ids), "packed batches reuse the supplied ID storage");
    Check(input.cu_seqlens_q() == std::vector<int>{0, 3, 6}, "packed ID boundaries");
    const auto snapshot = model.prepare_input_ids(input, device);
    Check(!snapshot.shares_storage(ids), "training needs a snapshot");
    const auto host = snapshot.to(Device::kCPU);
    Check(std::equal(tokens, tokens + 6, static_cast<const std::int32_t*>(host.data_ptr())), "training preserves token order");
    {
        NoGradGuard guard;
        Check(model.prepare_input_ids(input, device).shares_storage(ids), "inference reads the batch directly");
    }
    CheckThrows<std::invalid_argument>([&] { ModelInput(input.batches(), ids.narrow(0, 0, 5)); }, "reject a short ID batch");
    CheckThrows<std::invalid_argument>([&] { ModelInput({}, ids); }, "empty batches cannot contain token IDs");
    CheckThrows<std::invalid_argument>([&] { ModelInput(input.batches(), {}); }, "nonempty batches require token IDs");
    CheckThrows<std::invalid_argument>([&] {
        ModelInput({{std::numeric_limits<int>::max(), 0, {}, false}}, ids);
    },
                                       "reject oversized metadata before allocating per-token storage");
    const auto strided = ids.reshape({3, 2}).transpose(0, 1)[0];
    CheckThrows<std::invalid_argument>([&] { ModelInput({{3, 0, {}, false}}, strided); }, "reject strided packed IDs");
    CheckThrows<std::invalid_argument>([&] { ModelInput({{0, 0, {}, false}}, Tensor()); }, "reject zero-length items");
    CheckThrows<std::invalid_argument>([&] { input.validate_ids(4); }, "check context length for every request");
}

void CheckPagedBatchForward(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 8, 8, 2, 2};
    GPT model(config, device);
    InitializeGPT(model, 7);
    const SchedulerConfig scheduler_config{2};
    Scheduler scheduler(scheduler_config, MakeBlockManagerConfig(config, 3, device));
    std::vector<RequestResult> results;

    const std::vector<std::int32_t> prefill{2, 4, 5, 7, 3, 6, 8, 10};
    const std::vector<std::int32_t> decode{2, 4, 5, 7, 9};
    BlockManager reference_blocks(MakeBlockManagerConfig(config, 2, device));
    const auto reference_pages = reference_blocks.allocate_block(2);
    Check(reference_pages.has_value(), "allocate one-shot reference pages");
    const auto reference_table = reference_blocks.block_table(*reference_pages, 0);
    const auto full_forward = [&](const std::vector<std::int32_t>& tokens) {
        const Tensor ids(tokens.data(), {static_cast<int>(tokens.size())}, Dtype::kInt32, device);
        return model.forward(ModelInput({{tokens.size(), 0, reference_table, false}}, ids), false);
    };
    const auto expected_prefill = full_forward(prefill);
    const auto expected_decode = full_forward(decode).narrow(0, 4, 1);
    for (BlockId page : *reference_pages) reference_blocks.release_block(page);

    // 块大小为 4。第二轮从第一个块的最后一格续写，再跨入第二个块。
    Scheduler chunked({1, 4, 3}, MakeBlockManagerConfig(config, 2, device));
    const auto chunk_id = chunked.add_request(prefill, 0).req_id.value();
    int offset = 0;
    for (int count : {3, 3, 2}) {
        const auto chunk = chunked.schedule(results);
        Check(chunk.cu_seqlens_q() == std::vector<int>{0, count} &&
                  chunk.batches().front().kv_len() == static_cast<std::size_t>(offset),
              "chunked prefill boundaries");
        CheckNear(model.forward(chunk, false), expected_prefill.narrow(0, offset, count), "chunked prefill differs from one-shot forward");
        chunked.update_from_output(chunk, ModelOutput{{{chunk_id, {}, std::nullopt}}}, results);
        offset += count;
    }
    Check(!chunked.has_unfinished_requests(), "prefill-only request must finish after its last chunk");

    // 同轮 prefill：第一条写入公共页，第二条只算自己的第 5 个 token。
    Scheduler shared(scheduler_config, MakeBlockManagerConfig(config, 3, device));
    shared.add_request(prefill, 0);
    shared.add_request(decode, 0);
    const auto batch = shared.schedule(results);
    Check(batch.cu_seqlens_q() == std::vector<int>{0, 8, 9}, "compute the shared page only once");
    const auto& ids = batch.input_ids();
    Check(ids.device() == Device::kCPU && ids.is_contiguous() && ids.size(0) == 9, "one packed CPU batch");
    const auto* tokens = static_cast<const std::int32_t*>(ids.data_ptr());
    Check(std::equal(prefill.begin(), prefill.end(), tokens) && tokens[8] == 9, "skip the shared prefix when packing");
    auto snapshot = batch.pack_ids(Device::kCPU, config.context_length);
    Check(!snapshot.shares_storage(ids), "pack_ids must return an independent snapshot");
    snapshot.zero_();
    const auto shared_logits = model.forward(batch, false);
    CheckNear(shared_logits.narrow(0, 0, 8), expected_prefill, "shared prefix writer logits");
    CheckNear(shared_logits.narrow(0, 8, 1), expected_decode, "shared prefix reader logits");

    const auto decode_id = scheduler.add_request({2, 4, 5, 7}, 2).req_id.value();
    const auto prefix = scheduler.schedule(results);
    model.forward(prefix, false);
    scheduler.update_from_output(prefix, ModelOutput{{{decode_id, {}, 9}}}, results);
    scheduler.add_request(prefill, 1);
    const auto mixed = scheduler.schedule(results);
    const auto& previous = prefix.input_ids();
    Check(std::equal(prefill.begin(), prefill.begin() + 4, static_cast<const std::int32_t*>(previous.data_ptr())),
          "the next schedule must not replace the previous input");
    Check(mixed.batches().size() == 2 && mixed.batches()[0].is_decode() && mixed.batches()[1].is_prefill(),
          "scheduler batches decode with prefix-cached prefill");
    const auto& item = mixed.batches()[1];
    const auto& decode_addresses = mixed.batches()[0].block_addresses();
    Check(item.kv_len() == 4 && item.block_addresses().size() == 2, "prefill uses the cached prefix");
    Check(item.block_addresses()[0] == decode_addresses[0] && item.block_addresses()[1] != decode_addresses[1],
          "requests share their read page but not their write pages");

    Check(mixed.cu_seqlens_q() == std::vector<int>{0, 1, 5}, "ragged query boundaries");
    const auto logits = model.forward(mixed, false);
    CheckNear(logits.narrow(0, 0, 1), expected_decode, "paged decode differs from one-shot forward");
    CheckNear(logits.narrow(0, 1, 4), expected_prefill.narrow(0, 4, 4), "paged prefill differs from one-shot forward");
    const auto last = model.forward(mixed, true);
    Check(last.shape() == std::vector<int>{2, config.vocab_size}, "one logits row per mixed request");
    CheckNear(last[0], logits[0], "decode token before a longer prefill");
    CheckNear(last[1], logits[4], "last prefill token after a cached prefix");
}

void CheckPackedRoPE(Device device, Dtype dtype, bool interleaved) {
    constexpr int q_heads = 4, kv_heads = 2, width = 64;
    constexpr int heads = q_heads + kv_heads, channels = heads * width;
    constexpr float base = 100000.0f;
    // 首次 prefill、decode 和续算 prefill 混排；RoPE 只需要位置，不需要 KV 页。
    const std::vector<ModelInputItem> batch{{3, 0, {}, false}, {1, 127, {}, true}, {2, 5, {}, false}};
    const auto matrix = [device, dtype](int seed) {
        std::vector<float> values(6 * channels);
        for (int i = 0; i < 6 * channels; ++i) values[i] = ((i * seed + 3) % 17 - 8) * 0.125f;
        return Tensor(values.data(), {6, channels}, Dtype::kFloat32, device).to(dtype);
    };
    Tensor x = matrix(7);
    x.requires_grad_(true);
    const auto output = packed_rope(x, heads, ModelInput(batch, Tensor({6}, Dtype::kInt32)).position_ids(device),
                                    base, interleaved);
    // 此时临时 ModelInput 已销毁，反向仍需使用前向的各段位置。
    const auto upstream = matrix(9);
    RunBackward(output, upstream);

    const std::int32_t data[] = {0, -1, 1, -1, 2, -1, 127, -1, 5, -1, 6, -1};
    Tensor storage(data, {6, 2}, Dtype::kInt32, device);
    const auto ids = storage.transpose(0, 1)[0];
    int start = 0;
    for (const auto& item : batch) {
        const int count = static_cast<int>(item.num_input_tokens()), position = static_cast<int>(item.kv_len());
        auto segment = x.detach().narrow(0, start, count);
        segment.requires_grad_(true);
        const auto expected = interleaved ? rope(segment, heads, base, position)
                                          : packed_rope(segment, heads, ids.narrow(0, start, count), base, false);
        RunBackward(expected, upstream.narrow(0, start, count));
        CheckNear(output.narrow(0, start, count).to(Dtype::kFloat32), expected.to(Dtype::kFloat32),
                  "packed RoPE position differs from single sequence");
        CheckNear(x.grad().narrow(0, start, count).to(Dtype::kFloat32), segment.grad().to(Dtype::kFloat32),
                  "packed RoPE gradient after ModelInput destruction");
        start += count;
    }

    // 将 [K | Q] 拆成两个非连续视图，融合旋转应与一次旋转全部头一致。
    const auto query = [](const Tensor& t) { return t.narrow(1, kv_heads * width, q_heads * width); };
    const auto key = [](const Tensor& t) { return t.narrow(1, 0, kv_heads * width); };
    auto q = query(x.detach()), k = key(x.detach());
    q.requires_grad_(true);
    k.requires_grad_(true);
    const auto [rotated_q, rotated_k] = packed_rope(q, k, q_heads, ids, base, interleaved);
    CheckNear(rotated_q.to(Dtype::kFloat32), query(output).to(Dtype::kFloat32), "fused RoPE Q");
    CheckNear(rotated_k.to(Dtype::kFloat32), key(output).to(Dtype::kFloat32), "fused RoPE K");
    RunBackward(rotated_q, query(upstream));
    Check(!k.has_grad(), "Q backward must not write the K gradient");
    RunBackward(rotated_k, key(upstream));
    CheckNear(q.grad().to(Dtype::kFloat32), query(x.grad()).to(Dtype::kFloat32), "fused RoPE Q gradient");
    CheckNear(k.grad().to(Dtype::kFloat32), key(x.grad()).to(Dtype::kFloat32), "fused RoPE K gradient");

    CheckThrows<std::invalid_argument>([&] { packed_rope(q, k.narrow(0, 0, 5), q_heads, ids); }, "RoPE K row count");
    CheckThrows<std::invalid_argument>([&] { packed_rope(q, k.narrow(1, 0, width - 2), q_heads, ids); },
                                       "RoPE K must contain whole heads");
    const auto other = dtype == Dtype::kFloat32 ? Dtype::kBFloat16 : Dtype::kFloat32;
    CheckThrows<std::invalid_argument>([&] { packed_rope(q, k.to(other), q_heads, ids); }, "RoPE K dtype");

    // 独立的位置向量也可以是非连续视图；反向需检查原存储而不是连续副本的版本。
    const auto rotated = packed_rope(x, heads, ids, base, interleaved);
    CheckNear(rotated.to(Dtype::kFloat32), output.to(Dtype::kFloat32), "strided RoPE positions");
    const auto key_only = packed_rope(q.detach(), k, q_heads, ids, base, interleaved);
    Check(!key_only.first.grad_node() && key_only.second.grad_node(), "only K needs a RoPE gradient");
    storage.zero_();
    CheckThrows<std::logic_error>([&] { RunBackward(rotated, upstream); }, "modified RoPE positions");
    CheckThrows<std::logic_error>([&] { RunBackward(key_only.second, key(upstream)); }, "modified fused RoPE positions");
    CheckThrows<std::invalid_argument>([&] { packed_rope(x, heads, ids.narrow(0, 0, 5)); }, "missing RoPE position");
    CheckThrows<std::invalid_argument>([&] { packed_rope(x, heads, ids.unsqueeze(0)); }, "RoPE positions must be a vector");
    CheckThrows<std::invalid_argument>([&] { packed_rope(x, heads, ids.to(Dtype::kFloat32)); }, "RoPE positions must be Int32");
    if (device == Device::kCUDA) {
        CheckThrows<std::invalid_argument>([&] { packed_rope(x, heads, ids.to(Device::kCPU)); }, "RoPE position device");
        CheckThrows<std::invalid_argument>([&] { packed_rope(q, k.to(Device::kCPU), q_heads, ids); }, "RoPE K device");
    }
}

void CheckPagedGQA(Device device, Dtype dtype, const std::vector<int>& lengths, Dtype cache_dtype = Dtype::kFloat32) {
    NogradNode no_grad;
    constexpr int heads = 9, kv_heads = 3, width = 64;
    constexpr int channels = heads * width, kv_width = kv_heads * width;
    const int last_rows = lengths.back();
    std::size_t page_count = 0;
    for (int rows : lengths) page_count += rows / kBlockSize + 1;
    BlockManager blocks(MakeBlockManagerConfig({16, 64, kv_width, kv_heads, 1}, page_count, device, cache_dtype));
    std::vector<ModelInputItem> batch;
    int total_rows = 0;
    for (int rows : lengths) {
        total_rows += rows;
        // 每条请求预留一个 decode 位置，物理页逆序排列。
        auto pages = blocks.allocate_block(rows / kBlockSize + 1).value();
        std::reverse(pages.begin(), pages.end());
        batch.emplace_back(rows, 0, blocks.block_table(pages, 0), false);
    }
    const ModelInput prefill(batch, Tensor({total_rows}, Dtype::kInt32));
    const auto& item = batch.back();
    const ModelInput decode({{1, item.num_input_tokens(), item.block_table(), true}}, Tensor({1}, Dtype::kInt32, device));
    const int prefill_rows = prefill.cu_seqlens_q().back();
    const auto matrix = [device, dtype, prefill_rows](int cols, int seed) {
        std::vector<float> values((prefill_rows + 1) * cols);
        for (int i = 0; i < (prefill_rows + 1) * cols; ++i) values[i] = ((i * seed + 3) % 509 - 254) / 255.0f;
        return Tensor(values.data(), {prefill_rows + 1, cols}, Dtype::kFloat32, device).to(dtype);
    };
    auto q = matrix(channels, 7), k = matrix(kv_width, 11), v = matrix(kv_width, 13);
    // 最后一条请求的首行只能看到自己。Q 为零，漏掉任一侧的掩码都会混入其他行的 V。
    const int last_start = prefill_rows - last_rows;
    q[last_start].zero_();
    v[last_start].fill_(1.0f);

    // 将每个 KV 头重复三次，按请求独立做一次 FP32 稠密因果注意力，包含最后的 decode 行。
    const auto reference = [&](int start, int count) {
        const auto expand = [&](const Tensor& kv) {
            const auto by_head = kv.narrow(0, start, count).to(Dtype::kFloat32).reshape({count, kv_heads, 1, width});
            return by_head.broadcast({count, kv_heads, heads / kv_heads, width}).reshape({count, channels});
        };
        AttentionCache cache{Tensor({count, channels}, Dtype::kFloat32, device),
                             Tensor({count, channels}, Dtype::kFloat32, device), 0};
        return causal_attention(q.narrow(0, start, count).to(Dtype::kFloat32), expand(k), expand(v), heads, cache);
    };
    const auto expected_last = reference(last_start, last_rows + 1);
    const auto output = paged_causal_attention(q.narrow(0, 0, prefill_rows), k.narrow(0, 0, prefill_rows),
                                               v.narrow(0, 0, prefill_rows), heads, prefill, 0);
    const float tolerance = dtype == Dtype::kFloat16 ? 5e-4f : 4e-3f;
    Check(output.dtype() == dtype && output.device() == device, "paged GQA prefill metadata");
    const auto actual = output.to(Dtype::kFloat32);
    const auto& offsets = prefill.cu_seqlens_q();
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const int start = offsets[i], count = offsets[i + 1] - start;
        const auto expected = start == last_start ? expected_last.narrow(0, 0, count) : reference(start, count);
        CheckNear(actual.narrow(0, start, count), expected, "paged GQA causal prefill and request boundary", tolerance);
    }

    // 对 FP32 缓存再用 FP32 读取同一批历史，避免输出舍入掩盖 KV 精度损失。
    for (const auto step_dtype : {dtype, Dtype::kFloat32}) {
        if (step_dtype != cache_dtype && cache_dtype != Dtype::kFloat32) continue;
        const auto last = [&](const Tensor& x) { return x.narrow(0, prefill_rows, 1).to(step_dtype); };
        const auto step = paged_causal_attention(last(q), last(k), last(v), heads, decode, 0);
        Check(step.dtype() == step_dtype && step.device() == device, "paged GQA decode metadata");
        CheckNear(step.to(Dtype::kFloat32), expected_last.narrow(0, last_rows, 1), "paged GQA decode across pages",
                  step_dtype == dtype ? tolerance : 2e-5f);
    }
}

void CheckPagedPV(Device device, Dtype dtype) {
    NogradNode no_grad;
    constexpr int rows = 256, heads = 32, width = 64, kv_heads = 4;
    constexpr int channels = heads * width, kv = kv_heads * width;
    BlockManager blocks(MakeBlockManagerConfig({16, 64, kv, kv_heads, 1}, rows / kBlockSize, device));
    const auto pages = blocks.allocate_block(rows / kBlockSize).value();
    const ModelInput input({{rows, 0, blocks.block_table(pages, 0), false}}, Tensor({rows}, Dtype::kInt32, device));
    std::vector<float> q(rows * channels), k(rows * kv), v(rows * kv);
    constexpr int group = channels / kv_heads;
    for (int i = 0; i < rows; ++i) {
        q[i * channels] = 1.0f;
        q[i * channels + group] = 8192.0f;
        q[i * channels + group + 1] = 1.0f;
        q[i * channels + 2 * group] = 1.0f;
    }

    // 两个权重都舍入为 1 时，若丢弃残差，正负 V 将完全抵消。
    k[0] = -1.0f / 1024;
    v[0] = rows;
    v[kv] = -rows;
    // 点积为 2^25 和 2^25 + 4。换底前先求差，才能保留 0.5 的 logit 间距。
    k[width] = k[kv + width] = 4096.0f;
    k[kv + width + 1] = 4.0f;
    v[width] = 1.0f;
    if (dtype == Dtype::kFloat16) {
        // 单个概率低于 FP16 范围，乘 V 后的总贡献不能丢。
        for (int i = 1; i < rows; ++i) {
            k[i * kv + 2 * width] = -217.0f;
            v[i * kv + 2 * width] = 65504.0f;
        }
    } else {
        // 若先以权重高位 1 计算，两项相加将溢出，之后再补残差已经来不及。
        k[2 * width] = -1.0f / 128;
        v[2 * width] = std::ldexp(255.0f, 120);
        v[kv + 2 * width] = std::ldexp(1.0f, 120);
    }
    v[(rows - 1) * kv + 3 * width] = std::numeric_limits<float>::quiet_NaN();

    const auto matrix = [&](const std::vector<float>& data, int cols) {
        return Tensor(data.data(), {rows, cols}, Dtype::kFloat32, device).to(dtype);
    };
    const auto output = paged_causal_attention(matrix(q, channels), matrix(k, kv), matrix(v, kv), heads, input, 0)
                            .to(Dtype::kFloat32)
                            .to(Device::kCPU);
    const auto* y = static_cast<const float*>(output.data_ptr());
    const auto* last = y + (rows - 1) * channels;
    Check(std::abs(last[0] + 1.0f / 8192) < 1e-6f, "PV lost probability residual");
    Check(std::abs(y[channels + group] - 1.0 / (1.0 + std::exp(0.5))) < 0.002, "softmax lost logit difference");
    if (dtype == Dtype::kFloat16) {
        const double p = std::exp(-217.0 / 8) * (rows - 1);
        Check(std::abs(last[2 * group] - p * 65504 / (1 + p)) < 1e-7, "FP16 probability underflow");
    } else {
        const double p = std::exp(-1.0 / 1024);
        const double expected = std::ldexp(255 * p + 1, 120) / (rows - 1 + p);
        Check(std::abs(last[2 * group] / expected - 1) < 0.004, "BF16 PV overflow");
    }
    Check(y[(rows - 2) * channels + 3 * group] == 0 && std::isnan(last[3 * group]), "PV leaked future NaN");
}

void CheckPagedBackward(Device device) {
    const GPTConfig config{16, 8, 4, 2, 1};
    BlockManager blocks(MakeBlockManagerConfig(config, 3, device));
    const auto first_pages = blocks.allocate_block(2).value();
    const auto second_pages = blocks.allocate_block(1).value();
    const auto first_table = blocks.block_table(first_pages, 0);
    const auto second_table = blocks.block_table(second_pages, 0);
    const auto matrix = [device](int rows, int seed) {
        std::vector<float> values(rows * 4);
        for (int i = 0; i < rows * 4; ++i) values[i] = ((i * seed + 3) % 17 - 8) * 0.125f;
        return Tensor(values.data(), {rows, 4}, Dtype::kFloat32, device);
    };

    const Tensor prefix_k = matrix(5, 3);
    const Tensor prefix_v = matrix(5, 5);
    const Tensor ids({5}, Dtype::kInt32, device);
    const ModelInput prefix({{5, 0, first_table, false}}, ids);
    const ModelInput input({{2, 5, first_table, true}, {3, 0, second_table, false}}, ids);
    const auto [pages, starts] = input.block_tables(Device::kCPU);
    Check(input.block_addresses().size() == 3 && pages[0] == first_table.addresses[0] &&
              pages[1] == first_table.addresses[1] && pages[2] == second_table.addresses[0],
          "packed KV page order");
    const std::size_t expected_starts[] = {0, 0, 2, 2, 2};
    Check(std::equal(expected_starts, expected_starts + 5, starts), "packed block starts");
    const auto& positions = input.position_ids(device);
    Check(positions.device() == device && positions.dtype() == Dtype::kInt32 && positions.shape() == std::vector<int>{5},
          "packed position metadata");
    const auto host = positions.to(Device::kCPU).contiguous();
    const std::int32_t expected[] = {5, 6, 0, 1, 2};
    Check(std::equal(expected, expected + 5, static_cast<const std::int32_t*>(host.data_ptr())), "packed positions");
    Tensor q = matrix(5, 7), k = matrix(5, 11), v = matrix(5, 13);
    CheckThrows<std::invalid_argument>([&] {
        paged_causal_attention(q, k.narrow(1, 0, 3), v.narrow(1, 0, 3), 2, input, 0);
    },
                                       "KV channels must contain whole heads");
    CheckThrows<std::invalid_argument>([&] {
        paged_causal_attention(q, k, Tensor(v.shape(), Dtype::kInt32, device), 2, input, 0);
    },
                                       "V must match the attention dtype");

    // Q/K/V 各有 5 行，只改变同一物理页的读写顺序和写入长度。
    const auto one = ids.narrow(0, 4, 1);
    const KVBlockTable first_page{first_table.dtype, {first_table.addresses[0]}, first_table.device};
    const ModelInputItem writer{4, 0, first_page, false};
    const ModelInputItem reader{1, 4, first_table, false};
    const ModelInputItem partial{1, 0, first_page, false};
    const ModelInputItem narrow{1, 0, {Dtype::kBFloat16, {second_table.addresses[0]}, second_table.device}, false};
    CheckThrows<std::invalid_argument>([&] { ModelInput({writer, narrow}, ids); }, "mixed KV cache dtypes");
    CheckThrows<std::invalid_argument>([&] {
        paged_causal_attention(q[0].unsqueeze(0), k[0].unsqueeze(0), v[0].unsqueeze(0), 2, ModelInput({narrow}, one), 0);
    },
                                       "FP32 activations cannot use BF16 pages");
    // 页地址在整批上传前检查，不把非法指针交给 CPU 或 CUDA 内核。
    auto* misaligned = static_cast<std::byte*>(first_page.addresses[0]) + 2;
    for (void* address : {static_cast<void*>(nullptr), static_cast<void*>(misaligned)}) {
        const ModelInput invalid({{1, 0, {Dtype::kBFloat16, {address}, device}, false}}, one);
        CheckThrows<std::invalid_argument>([&] { invalid.validate_blocks(false); }, "invalid KV block address");
    }
    const ModelInputItem long_reader{4, 4, first_table, false};
    CheckThrows<std::invalid_argument>([&] { paged_causal_attention(q, k, v, 2, ModelInput({reader, writer}, ids), 0); },
                                       "a reader cannot precede its KV writer");
    CheckThrows<std::invalid_argument>([&] { paged_causal_attention(q, k, v, 2, ModelInput({writer, partial}, ids), 0); },
                                       "a KV page cannot have two writers");
    CheckThrows<std::invalid_argument>([&] { paged_causal_attention(q, k, v, 2, ModelInput({partial, long_reader}, ids), 0); },
                                       "a partially written page cannot be shared");

    // 同一个批次在推理时可以共享整页，开启梯度后必须重新校验。
    const ModelInput shared({writer, reader}, ids);
    const Tensor shared_output = paged_causal_attention(q, k, v, 2, shared, 0);
    CheckNear(shared_output, paged_causal_attention(q, k, v, 2, prefix, 0), "shared KV page differs from full prefill");
    Tensor q_ref = q.clone(), k_ref = k.clone(), v_ref = v.clone();
    for (auto* tensor : {&q, &k, &v, &q_ref, &k_ref, &v_ref}) tensor->requires_grad_(true);
    CheckThrows<std::invalid_argument>([&] { paged_causal_attention(q, k, v, 2, shared, 0); },
                                       "same-batch KV sharing must not record gradients");

    paged_causal_attention(prefix_k, prefix_k, prefix_v, 2, prefix, 0);
    const auto [rotated_q, rotated_k] = packed_rope(q, k, 2, positions);
    const Tensor output = paged_causal_attention(rotated_q, rotated_k, v, 2, input, 0);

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

    auto alias = positions;
    alias[0].zero_();
    CheckThrows<std::logic_error>([&] { paged_causal_attention(q, k, v, 2, input, 0); },
                                  "paged attention must reject modified positions");
}

void CheckPagedGPTBackward(Device device) {
    const GPTConfig config{16, 8, 4, 2, 1};
    GPT model(config, device);
    InitializeGPT(model, 7);
    BlockManager blocks(MakeBlockManagerConfig(config, 2, device));
    const auto a = blocks.allocate_block(1).value();
    const auto b = blocks.allocate_block(1).value();
    const std::int32_t tokens[] = {2, 3, 4, 5, 6};
    const ModelInput input({{2, 0, blocks.block_table(a, 0), false}, {3, 0, blocks.block_table(b, 0), false}},
                           Tensor(tokens, {5}, Dtype::kInt32, device));
    model.forward(input, false).sum().backward();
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
        Check(argc == 2 || argc == 3, "expected path to inference YAML config and optional CUDA device");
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
        CheckBufferManager(device);
        CheckLastTokenRows(device);
        CheckBlockPoolStorage(device);
        CheckLlamaBuffers(device, Dtype::kFloat32, 4);
        CheckLlamaBuffers(device, Dtype::kBFloat16, 4);
        CheckLlamaBuffers(device, Dtype::kBFloat16, 64);
        CheckIncrementalForward(device);
        CheckBatchDecode(device);
        CheckPackedIds(device);
        CheckPagedBatchForward(device);
        CheckPackedRoPE(device, Dtype::kFloat32, true);
        CheckPackedRoPE(device, Dtype::kBFloat16, false);
        for (const auto dtype : {Dtype::kFloat16, Dtype::kBFloat16}) {
            // 前两组同为 128 行，单条长度不同。再测双缓冲轮换和每组两行。
            CheckPagedGQA(device, dtype, {32, 32, 32, 32});
            CheckPagedGQA(device, dtype, {64, 64});
            CheckPagedGQA(device, dtype, {160});
            CheckPagedGQA(device, dtype, {320});
            CheckPagedGQA(device, dtype, {256, 256, 256, 256});
            if (device == Device::kCUDA) {
                // 每个 warp 独算 16 行，分别由 2、4 个 warp 共享 K/V。
                CheckPagedGQA(device, dtype, {384, 384, 384, 384});
                CheckPagedGQA(device, dtype, std::vector<int>(16, 192));
            }
            // 变长序列覆盖尾块。
            CheckPagedGQA(device, dtype, {1, 15, 19, 48});
            // 同精度页分别覆盖单 warp、块内合并和跨块合并。
            CheckPagedGQA(device, dtype, {14}, dtype);
            CheckPagedGQA(device, dtype, {1, 17, 33}, dtype);
            CheckPagedGQA(device, dtype, {259}, dtype);
            CheckPagedPV(device, dtype);
        }
        CheckPagedBackward(device);
        CheckPagedGPTBackward(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
