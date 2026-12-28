#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef TRANSFORMER_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/models/layers/simple_decoder_layer.h"
#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/ops/sample.h"
#include "mini_infer/ops/transformer.h"

namespace {
using namespace mtensor;
#ifdef TRANSFORMER_TEST_CUDA
constexpr Device kDevice = Device::kCUDA;
#else
constexpr Device kDevice = Device::kCPU;
#endif
constexpr Dtype kFloat = Dtype::kFloat32;

void Expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<float> Values(const Tensor& x) {
    NogradNode guard;
    const Tensor host = x.contiguous().to(Device::kCPU);
    const auto* values = static_cast<const float*>(host.data_ptr());
    return {values, values + host.numel()};
}

void ExpectNear(const Tensor& result, const std::vector<float>& expected, const char* message,
                float tolerance = 2e-5f) {
    const std::vector<float> actual = Values(result);
    Expect(actual.size() == expected.size(), message);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        Expect(std::abs(actual[i] - expected[i]) <= tolerance, message);
    }
}

template <class Error, class Action>
void ExpectError(Action action, const char* message) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void CheckEmbedding() {
    const float weight_data[] = {1, 2, 3, 4, 5, 6};
    Tensor source(weight_data, {2, 3}, kFloat, kDevice);
    source.requires_grad_(true);
    const Tensor weight = source.transpose(0, 1);
    const std::int32_t index_data[] = {2, -1, 0, -1, 2, -1};
    Tensor index_storage(index_data, {3, 2}, Dtype::kInt32, kDevice);
    const Tensor indices = index_storage.narrow(1, 0, 1).squeeze(1);
    Tensor result = embedding(weight, indices);
    Expect(result.shape() == std::vector<int>({3, 2}), "embedding output shape");
    ExpectNear(result, {3, 6, 1, 4, 3, 6}, "embedding gather with strides");
    result.sum().backward();
    ExpectNear(source.grad(), {1, 0, 2, 1, 0, 2}, "embedding scatter-add for repeated tokens");

    {
        NoGradGuard guard;
        Tensor out(result.shape(), kFloat, kDevice);
        Expect(&embedding_out(weight, indices, out) == &out && out.version() == 1, "embedding reuses output");
        ExpectNear(out, Values(result), "embedding_out with strides");
        const auto invalid = full({3}, -1, Dtype::kInt32, kDevice);
        ExpectError<std::out_of_range>([&] { embedding_out(weight, invalid, out); }, "embedding_out bounds");
        Expect(out.version() == 1, "invalid indices must leave the output untouched");
    }

    for (Dtype dtype : {Dtype::kFloat16, Dtype::kBFloat16}) {
        Tensor table = Tensor(weight_data, {2, 3}, kFloat, kDevice).to(dtype);
        table.requires_grad_(true);
        const std::int32_t ids[] = {1, 1, 1};
        Tensor gathered = embedding(table, Tensor(ids, {3}, Dtype::kInt32, kDevice));
        Expect(gathered.dtype() == dtype, "embedding output dtype");
        const float grads[] = {4096, 1, -4096, 1, 1, 1, -4096, -1, 4096};
        gathered.backward(Tensor(grads, {3, 3}, kFloat, kDevice).to(dtype));
        Expect(table.grad().dtype() == dtype, "embedding gradient dtype");
        ExpectNear(table.grad().to(kFloat), {0, 0, 0, 1, 1, 1}, "repeated embedding IDs must accumulate in FP32");
    }

    index_storage.fill_(0);
    ExpectError<std::logic_error>([&] { result.sum().backward(); }, "embedding index version");
    for (const std::int32_t invalid : {-1, 3}) {
        const std::int32_t mixed[] = {1, invalid};
        const Tensor bad_indices(mixed, {2}, Dtype::kInt32, kDevice);
        ExpectError<std::out_of_range>([&] { embedding(weight, bad_indices); }, "embedding bounds");
    }
}

void CheckGreedySample() {
    constexpr int vocab_size = 521;
    std::vector<float> values(vocab_size * 3, -10.0f);
    values[520 * 3] = -2.0f;
    values[31 * 3 + 2] = -1.0f;
    values[513 * 3 + 2] = -1.0f;
    Tensor source(values.data(), {vocab_size, 3}, kFloat, kDevice);
    source.requires_grad_(true);
    const Tensor logits = source.transpose(0, 1);
    const Tensor result = greedy_sample(logits, {2, 0, 2});
    Expect(result.shape() == std::vector<int>{3} && result.dtype() == Dtype::kInt32 && result.device() == kDevice,
           "greedy_sample output metadata");
    Expect(!result.grad_node() && !result.requires_grad(), "sampled token IDs must not record gradients");
    const Tensor host = result.to(Device::kCPU);
    const auto* ids = static_cast<const std::int32_t*>(host.data_ptr());
    Expect(ids[0] == 31 && ids[1] == 520 && ids[2] == 31, "greedy_sample row order, strides and first maximum");

    ExpectError<std::out_of_range>([&] { greedy_sample(logits, {-1}); }, "negative sampling row");
    ExpectError<std::out_of_range>([&] { greedy_sample(logits, {3}); }, "sampling row past the batch");
    ExpectError<std::invalid_argument>([&] { greedy_sample(logits, {}); }, "empty sampling rows");
    ExpectError<std::invalid_argument>([&] { greedy_sample(logits[0], {0}); }, "sampling needs a matrix");
    ExpectError<std::invalid_argument>([&] { greedy_sample(Tensor({1, 2}, Dtype::kInt32, kDevice), {0}); },
                                       "sampling needs FP32 logits");
}

void CheckRoPE() {
    const float values[] = {1, 1, 0, 2, 1, 1, 0, -1, 1, 1, 0, 3, 1, 1, 0, 4};
    Tensor source(values, {8, 2}, kFloat, kDevice);
    source.requires_grad_(true);
    const Tensor input = source.transpose(0, 1);
    Tensor result = rope(input, 2);
    const float c = std::cos(1.0f);
    const float s = std::sin(1.0f);
    const float c2 = std::cos(0.01f);
    const float s2 = std::sin(0.01f);
    ExpectNear(result, {1, 0, 1, 0, 1, 0, 1, 0,
                        c - 2 * s, s + 2 * c, c2 + s2, s2 - c2,
                        c - 3 * s, s + 3 * c, c2 - 4 * s2, s2 + 4 * c2},
               "rope rotation, frequency and head reset");
    result.backward(input.detach());
    ExpectNear(source.grad().transpose(0, 1), {1, 0, 1, 0, 1, 0, 1, 0,
                                             c + 2 * s, 2 * c - s, c2 - s2, -c2 - s2,
                                             c + 3 * s, 3 * c - s, c2 + 4 * s2, 4 * c2 - s2},
               "rope inverse rotation in backward");
}

void CheckRoPECache() {
    const std::int32_t positions[] = {2047, 2048, -1};
    const Tensor position_ids(positions, {3}, Dtype::kInt32, kDevice);
    const float values[] = {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
    Tensor x(values, {3, 4}, kFloat, kDevice);
    x.requires_grad_(true);
    const auto expected = [&](float frequency, float sign) {
        std::vector<float> result;
        for (const float pos : positions) {
            result.insert(result.end(), {std::cos(pos), sign * std::sin(pos),
                                         std::cos(pos * frequency), sign * std::sin(pos * frequency)});
        }
        return result;
    };
    // 头宽为 4，第二对通道的频率为 1 / sqrt(base)。前后向之间切换底数。
    const auto output = packed_rope(x, 1, position_ids, 16.0f);
    ExpectNear(output, expected(0.25f, 1.0f), "RoPE cache boundary and fallback");
    ExpectNear(packed_rope(x, 1, position_ids, 256.0f), expected(0.0625f, 1.0f), "RoPE cache base change");
    RunBackward(output, x.detach());
    ExpectNear(x.grad(), expected(0.25f, -1.0f), "RoPE backward after cache replacement");
}

void CheckAttentionBuffers(int width, Dtype dtype, bool interleaved) {
    BlockManagerConfig config;
    config.block_size = 2;
    config.num_layers = 1;
    config.kv_width = width;
    config.device = kDevice;
    config.budget_bytes = config.block_stride_bytes();
    BlockManager blocks(config);
    const auto pages = blocks.block_table(blocks.allocate_block(1).value(), 0);
    const auto ids = full({2}, 1, Dtype::kInt32, kDevice);
    const ModelInput batch({{ids.numel(), 0, pages, false}}, ids);
    Expect(batch.kv_cache_device() == kDevice, "KV cache must retain the block pool device");
    const auto& positions = batch.position_ids(kDevice);
    auto q = full({2, 2 * width}, 0.5f, dtype, kDevice);
    auto k = full({2, width}, -0.25f, dtype, kDevice);
    auto v = full({2, width}, 1.0f, dtype, kDevice);
    v[1].zero_();
    Tensor out(q.shape(), dtype, kDevice);
    ExpectError<std::invalid_argument>([&] { packed_rope_(q, k, 2, positions); }, "in-place RoPE requires no-grad");
    ExpectError<std::invalid_argument>([&] { paged_causal_attention_out(q, k, v, 2, batch, 0, out); },
                                       "attention output requires no-grad");

    NoGradGuard guard;
    const auto q_version = q.version(), k_version = k.version();
    ExpectError<std::invalid_argument>([&] { packed_rope_(q, q, 2, positions); }, "in-place RoPE must reject aliases");
    auto strided_k = full({width, 2}, 1.0f, dtype, kDevice).transpose(0, 1);
    ExpectError<std::invalid_argument>([&] { packed_rope_(q, strided_k, 2, positions); },
                                       "in-place RoPE requires contiguous K");
    auto trainable_k = k.clone();
    trainable_k.requires_grad_(true);
    ExpectError<std::invalid_argument>([&] { packed_rope_(q, trainable_k, 2, positions); },
                                       "in-place RoPE must reject trainable K before writing Q");
    const auto rotated = packed_rope(q, k, 2, positions, 10000.0f, interleaved);
    packed_rope_(q, k, 2, positions, 10000.0f, interleaved);
    Expect(q.version() == q_version + 1 && k.version() == k_version + 1, "in-place RoPE versions");
    ExpectNear(q.to(kFloat), Values(rotated.first.to(kFloat)), "in-place RoPE Q", 0);
    ExpectNear(k.to(kFloat), Values(rotated.second.to(kFloat)), "in-place RoPE K", 0);

    Tensor fp32_buffer(q.shape(), kFloat, kDevice);
    const bool needs_fp32_buffer = paged_causal_attention_needs_fp32_buffer(width, dtype);
    Expect(needs_fp32_buffer == (width != 64 && dtype != kFloat), "paged attention FP32 buffer requirement");
    // 只改设备标记，保留本机有效地址，避免校验失效时访问异设备内存。
    auto wrong_pages = pages;
    wrong_pages.device = kDevice == Device::kCPU ? Device::kCUDA : Device::kCPU;
    const ModelInput wrong_device({{ids.numel(), 0, wrong_pages, false}}, ids);
    const std::vector<float> sentinel(2 * config.block_size * width, -1.0f);
    const auto bytes = sentinel.size() * sizeof(float);
    CopyBytes(pages.addresses[0], kDevice, sentinel.data(), Device::kCPU, bytes);
    ExpectError<std::invalid_argument>([&] { paged_causal_attention(q, k, v, 2, wrong_device, 0); },
                                       "paged attention must reject a KV cache on another device");
    ExpectError<std::invalid_argument>([&] {
        paged_causal_attention_out(q, k, v, 2, wrong_device, 0, out, needs_fp32_buffer ? &fp32_buffer : nullptr);
    },
                                       "paged attention output must reject a KV cache on another device");
    std::vector<float> after(sentinel.size());
    CopyBytes(after.data(), Device::kCPU, pages.addresses[0], kDevice, bytes);
    Expect(after == sentinel && out.version() == 0 && fp32_buffer.version() == 0,
           "a KV device mismatch must leave the cache and output buffers untouched");

    const auto expected = paged_causal_attention(q, k, v, 2, batch, 0);
    ExpectError<std::invalid_argument>([&] { paged_causal_attention_out(q, k, v, 2, batch, 0, q); },
                                       "attention output must not alias Q");
    if (needs_fp32_buffer) {
        ExpectError<std::invalid_argument>([&] { paged_causal_attention_out(q, k, v, 2, batch, 0, out); },
                                           "missing FP32 attention buffer");
        ExpectError<std::invalid_argument>([&] { paged_causal_attention_out(q, k, v, 2, batch, 0, out, &out); },
                                           "invalid FP32 attention buffer");
    }
    auto& actual = paged_causal_attention_out(q, k, v, 2, batch, 0, out, needs_fp32_buffer ? &fp32_buffer : nullptr);
    Expect(&actual == &out && out.version() == 1 && fp32_buffer.version() == (needs_fp32_buffer ? 1u : 0u),
           "attention must write each supplied buffer once");
    ExpectNear(actual.to(kFloat), Values(expected.to(kFloat)), "paged attention reusable output", 0);
}

void CheckEmbeddingLayer() {
    Embedding layer(3, 2, kDevice);
    auto parameters = layer.parameters();
    Expect(parameters.size() == 1 && parameters[0].shape() == std::vector<int>{3, 2} &&
               parameters[0].requires_grad(),
           "Embedding must register its trainable weight");
    const float weights[] = {1, 2, 3, 4, 5, 6};
    parameters[0].copy_(Tensor(weights, {3, 2}, kFloat, kDevice));
    const std::int32_t ids[] = {2, 0, 2};
    const Tensor indices(ids, {3}, Dtype::kInt32, kDevice);
    Tensor output = layer(indices);
    ExpectNear(output, {5, 6, 1, 2, 5, 6}, "Embedding lookup uses the registered weight");
    output.sum().backward();
    ExpectNear(parameters[0].grad(), {1, 1, 0, 0, 2, 2}, "Embedding registered weight gradient");
}

void CheckDecoderDimensions() {
    constexpr float eps = 1e-5f;
    ExpectError<std::invalid_argument>([=] { SimpleDecoderLayer layer(12, 4, eps, 0, kDevice); },
                                       "decoder must reject an odd head width");
    ExpectError<std::invalid_argument>([=] { SimpleDecoderLayer layer(8, 0, eps, 0, kDevice); },
                                       "decoder must reject zero heads");
    constexpr int too_wide = std::numeric_limits<int>::max() / 4 + 1;
    ExpectError<std::invalid_argument>([=] { SimpleDecoderLayer layer(too_wide, 1, eps, 0, kDevice); },
                                       "decoder must reject a 4C overflow before creating sublayers");
}

void CheckPagedDecoderForward() {
    constexpr float eps = 1.0f / 128;
    SimpleDecoderLayer layer(2, 1, eps, 0, kDevice);
    auto parameters = layer.parameters();
    struct ParameterCase {
        const char* name;
        std::vector<int> shape;
        std::vector<float> values;
    };
    const ParameterCase cases[] = {
        {"attention norm", {2}, {1, 0.75f}},
        {"Q", {2, 2}, {0.75f, -0.125f, 0.25f, 0.875f}},
        {"K", {2, 2}, {0.5f, 0.25f, -0.25f, 0.75f}},
        {"V", {2, 2}, {0.75f, -0.5f, 0.25f, 0.5f}},
        {"attention projection", {2, 2}, {0.75f, 0.25f, -0.25f, 0.5f}},
        {"MLP norm", {2}, {0.875f, 1.125f}},
        {"expand", {8, 2}, {0.5f, -0.25f, 0.25f, 0.625f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {"contract", {2, 8}, {0.625f, 0.125f, 0, 0, 0, 0, 0, 0, -0.375f, 0.5f, 0, 0, 0, 0, 0, 0}},
    };
    Expect(parameters.size() == 8, "decoder must register eight parameters");
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto& test = cases[i];
        Expect(parameters[i].shape() == test.shape && parameters[i].numel() == test.values.size() &&
                   parameters[i].requires_grad(),
               test.name);
        parameters[i].copy_(Tensor(test.values.data(), test.shape, kFloat, kDevice));
    }

    const float inputs[] = {0.5f, -0.25f, -0.375f, 0.75f};
    const std::int32_t ids[] = {0, 1};
    constexpr std::size_t block_size = 2;
    BlockManagerConfig block_manager_config;
    block_manager_config.block_size = block_size;
    block_manager_config.budget_bytes = AlignBlockSize(kDevice, 2 * block_size * 2 * sizeof(float));
    block_manager_config.num_layers = 1;
    block_manager_config.kv_width = 2;
    block_manager_config.device = kDevice;
    BlockManager blocks(block_manager_config);
    const auto pages = blocks.allocate_block(1);
    Expect(pages.has_value(), "allocate decoder KV page");
    const Tensor token_ids(ids, {2}, Dtype::kInt32, kDevice);
    const ModelInput batch({{token_ids.numel(), 0, blocks.block_table(*pages, 0), false}}, token_ids);
    const Tensor input(inputs, {2, 2}, kFloat, kDevice);
    const Tensor output = layer.forward(input, batch);
    Expect(output.shape() == input.shape() && output.dtype() == kFloat && output.device() == kDevice,
           "decoder output metadata");
    // 独立 FP64 参考：首个 token 只看自己，第二个以 RoPE 角度 1 看两个 token。
    ExpectNear(output, {1.68420063f, -0.69196362f, -0.57009009f, 1.25355682f}, "decoder forward");
    blocks.release_block(pages->front());
}

void CheckCrossEntropy() {
    const float logit_data[] = {1000, 1001, 1002, -1000, -1000, -1000};
    const std::int32_t label_data[] = {1, 0};
    Tensor logits(logit_data, {2, 3}, kFloat, kDevice);
    Tensor labels(label_data, {2}, Dtype::kInt32, kDevice);
    logits.requires_grad_(true);
    Tensor loss = cross_entropy(logits, labels);
    const float e1 = std::exp(-1.0f);
    const float e2 = std::exp(-2.0f);
    const float partition = 1 + e1 + e2;
    Expect(loss.is_scalar(), "mean cross entropy is scalar");
    ExpectNear(loss, {(1 + std::log(partition) + std::log(3.0f)) / 2}, "stable cross entropy");
    loss.backward(full({}, 2, kFloat, kDevice));
    ExpectNear(logits.grad(),
               {e2 / partition, e1 / partition - 1, 1 / partition, -2.0f / 3, 1.0f / 3, 1.0f / 3},
               "cross entropy gradient, mean and upstream scale");
    labels.fill_(0);
    ExpectError<std::logic_error>([&] { loss.backward(); }, "cross entropy target version");
}

void CheckCrossEntropyStrided() {
    const float values[] = {1000, -1000, 8, 1001, -1000, 8, 1002, 1000, 8, 997, 1000, 8};
    const std::int32_t ids[] = {2, -1, 0, -1, 1, -1};
    Tensor source(values, {4, 3}, kFloat, kDevice);
    source.requires_grad_(true);
    const Tensor logits = source.transpose(0, 1);
    const Tensor label_storage(ids, {3, 2}, Dtype::kInt32, kDevice);
    const Tensor labels = label_storage.narrow(1, 0, 1).squeeze(1);
    Tensor loss = cross_entropy(logits, labels);
    loss.backward(full({}, -5.0f, kFloat, kDevice));

    const float e1 = std::exp(-1.0f);
    const float e2 = std::exp(-2.0f);
    const float e5 = std::exp(-5.0f);
    const float partition = e2 + e1 + 1.0f + e5;
    const float expected_loss = (std::log(partition) + (2000.0f + std::log(2.0f)) + std::log(4.0f)) / 3;
    ExpectNear(loss, {expected_loss}, "cross entropy forward with an underflowed target probability", 2e-4f);
    const float scale = -5.0f / 3.0f;
    ExpectNear(source.grad().transpose(0, 1),
               {e2 / partition * scale, e1 / partition * scale,
                (1.0f / partition - 1.0f) * scale, e5 / partition * scale,
                -scale, 0.0f, 0.5f * scale, 0.5f * scale,
                0.25f * scale, -0.75f * scale, 0.25f * scale, 0.25f * scale},
               "cross entropy gradient with strided inputs and extreme logits", 3e-7f);
}

}  // namespace

int main() {
#ifdef TRANSFORMER_TEST_CUDA
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        return 77;
    }
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
#endif
    try {
        CheckEmbedding();
        CheckEmbeddingLayer();
        CheckGreedySample();
        CheckDecoderDimensions();
        CheckPagedDecoderForward();
        CheckRoPE();
        CheckRoPECache();
        CheckAttentionBuffers(4, kFloat, true);
        CheckAttentionBuffers(4, Dtype::kBFloat16, false);
        CheckAttentionBuffers(64, Dtype::kBFloat16, false);
        ExpectError<std::invalid_argument>([] { paged_causal_attention_needs_fp32_buffer(0, kFloat); },
                                           "invalid attention head width");
        ExpectError<std::invalid_argument>([] { paged_causal_attention_needs_fp32_buffer(64, Dtype::kInt32); },
                                           "invalid attention input dtype");
        CheckCrossEntropy();
        CheckCrossEntropyStrided();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Transformer operator tests passed\n";
}
