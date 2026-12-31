#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "../models/weight_init_fixture.h"

namespace {

using namespace mtensor;
using nlohmann::json;

constexpr int kHeads = 2;
constexpr int kChannels = 8;
constexpr std::size_t kBlockSize = 4;

Tensor Matrix(int rows, int seed, Device device, int channels = kChannels) {
    std::vector<float> values(rows * channels);
    for (int i = 0; i < rows * channels; ++i) values[i] = ((i * seed + 3) % 17 - 8) * 0.125f;
    return Tensor(values.data(), {rows, channels}, Dtype::kFloat32, device);
}

std::vector<float> Values(const Tensor& tensor) {
    const Tensor host = tensor.to(Dtype::kFloat32).to(Device::kCPU).contiguous();
    const auto* data = static_cast<const float*>(host.data_ptr());
    return {data, data + host.numel()};
}

json PackedRoPE(Device device, bool interleaved, Dtype dtype = Dtype::kFloat32) {
    Tensor x = Matrix(5, 7, device).to(dtype);
    x.requires_grad_(true);
    const std::int32_t positions[] = {5, 6, 0, 1, 2};
    const Tensor position_ids(positions, {5}, Dtype::kInt32, device);
    const Tensor upstream = Matrix(5, 9, device).to(dtype);
    const Tensor output = packed_rope(x, kHeads, position_ids, 10000.0f, interleaved);
    RunBackward(output, upstream);
    const Tensor dx = x.grad();
    if (output.dtype() != dtype || dx.dtype() != dtype ||
        output.device() != device || dx.device() != device ||
        output.shape() != x.shape() || dx.shape() != x.shape()) {
        throw std::runtime_error("packed RoPE output or gradient metadata mismatch");
    }
    // PyTorch 参考按两段的起始位置独立计算。
    return {{"dtype", dtype_name(dtype)}, {"interleaved", interleaved}, {"offsets", {0, 2, 5}}, {"positions", {5, 0}}, {"input", Values(x)}, {"upstream", Values(upstream)}, {"output", Values(output)}, {"dx", Values(dx)}};
}

json PagedAttention(Device device, int heads, int kv_heads, int decode_rows, Dtype dtype = Dtype::kFloat32,
                    Dtype cache_dtype = Dtype::kFloat32) {
    constexpr int head_dim = kChannels / kHeads;
    const int q_dim = heads * head_dim, kv_dim = kv_heads * head_dim;
    // 半精度页放在第二层，检查历史快照是否按元素大小换算层偏移。
    const int layer = cache_dtype == Dtype::kFloat32 ? 0 : 1;
    BlockManagerConfig block_manager_config;
    block_manager_config.block_size = kBlockSize;
    block_manager_config.kv_cache_dtype = cache_dtype;
    block_manager_config.num_layers = layer + 1;
    block_manager_config.kv_width = kv_dim;
    block_manager_config.device = device;
    block_manager_config.budget_bytes = 3 * block_manager_config.block_stride_bytes();
    BlockManager blocks(block_manager_config);
    const auto first = blocks.block_table(blocks.allocate_block(2).value(), 0);
    const auto second = blocks.block_table(blocks.allocate_block(1).value(), 0);
    const Tensor prefix_k = Matrix(5, 3, device, kv_dim).to(cache_dtype);
    const Tensor prefix_v = Matrix(5, 5, device, kv_dim).to(cache_dtype);
    const ModelInput prefix({{5, 0, first, false}}, Tensor({5}, Dtype::kInt32, device));
    const auto prefix_q = Matrix(5, 3, device, q_dim).to(cache_dtype);
    paged_causal_attention(prefix_q, prefix_k, prefix_v, heads, prefix, layer);

    const int rows = decode_rows + 3;
    const ModelInput input({{static_cast<std::size_t>(decode_rows), 5, first, true}, {3, 0, second, false}},
                           Tensor({rows}, Dtype::kInt32, device));
    auto q = Matrix(rows, 7, device, q_dim).to(dtype);
    auto k = Matrix(rows, 11, device, kv_dim).to(dtype);
    auto v = Matrix(rows, 13, device, kv_dim).to(dtype);
    for (auto* tensor : {&q, &k, &v}) tensor->requires_grad_(true);
    const Tensor upstream = Matrix(rows, 9, device, q_dim).to(dtype);
    const Tensor output = paged_causal_attention(q, k, v, heads, input, layer);
    // 覆盖原页，反向必须读取前向保存的历史快照。
    paged_causal_attention(prefix_q, prefix_v, prefix_k, heads, prefix, layer);
    RunBackward(output, upstream);
    if (output.dtype() != dtype || output.device() != device || output.shape() != q.shape()) {
        throw std::runtime_error("paged attention output metadata mismatch");
    }
    for (const auto* tensor : {&q, &k, &v}) {
        const Tensor grad = tensor->grad();
        if (grad.dtype() != dtype || grad.device() != device || grad.shape() != tensor->shape()) {
            throw std::runtime_error("paged attention gradient metadata mismatch");
        }
    }
    return {
        {"dtype", dtype_name(dtype)},
        {"kv_cache_dtype", dtype_name(input.kv_cache_dtype())},
        {"heads", heads},
        {"kv_heads", kv_heads},
        {"head_dim", head_dim},
        {"offsets", input.cu_seqlens_q()},
        {"prefix_k", Values(prefix_k)},
        {"prefix_v", Values(prefix_v)},
        {"q", Values(q)},
        {"k", Values(k)},
        {"v", Values(v)},
        {"upstream", Values(upstream)},
        {"output", Values(output)},
        {"dq", Values(q.grad())},
        {"dk", Values(k.grad())},
        {"dv", Values(v.grad())},
    };
}

void CheckUniformPrefill64(Device device, int batch_size) {
    NogradNode no_grad;
    constexpr int length = 128, heads = 8, kv_heads = 2, head_dim = 64;
    constexpr int kv_dim = kv_heads * head_dim;
    constexpr auto dtype = Dtype::kBFloat16;
    BlockManagerConfig config;
    config.device = device;
    config.block_size = kBlockSize;
    config.kv_cache_dtype = dtype;
    config.num_layers = 1;
    config.kv_width = kv_dim;
    const auto pages = length / config.block_size;
    config.budget_bytes = batch_size * pages * config.block_stride_bytes();
    BlockManager blocks(config);
    std::vector<ModelInputItem> batch;
    for (int i = 0; i < batch_size; ++i) {
        batch.emplace_back(length, 0, blocks.block_table(blocks.allocate_block(pages).value(), 0), false);
    }

    // QK 全为零，因果注意力就是当前请求和 KV 头的前缀均值；各位置的期望值均可用 BF16 精确表示。
    const int rows = batch_size * length;
    const ModelInput input(std::move(batch), Tensor({rows}, Dtype::kInt32, device));
    const auto q = full({rows, heads * head_dim}, 0.0f, dtype, device);
    const auto k = full({rows, kv_dim}, 0.0f, dtype, device);
    std::vector<float> values(rows * kv_dim);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < kv_dim; ++j) values[i * kv_dim + j] = i / length + i % length + j / head_dim;
    }
    const auto v = Tensor(values.data(), {rows, kv_dim}, Dtype::kFloat32, device).to(dtype);
    const auto output = Values(paged_causal_attention(q, k, v, heads, input, 0));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < heads * head_dim; ++j) {
            const int kv_head = j / head_dim / (heads / kv_heads);
            const float expected = i / length + kv_head + 0.5f * (i % length);
            if (output[i * heads * head_dim + j] != expected) throw std::runtime_error("D64 prefill prefix mean mismatch");
        }
    }
}

json SplitKVDecode(Device device, Dtype dtype, int rows, std::size_t history, Dtype cache_dtype = Dtype::kFloat32) {
    NogradNode no_grad;
    constexpr int heads = 9, kv_heads = 3, head_dim = 64;
    constexpr int q_dim = heads * head_dim, kv_dim = kv_heads * head_dim;
    BlockManagerConfig config;
    config.block_size = kBlockSize;
    config.kv_cache_dtype = cache_dtype;
    config.num_layers = 1;
    config.kv_width = kv_dim;
    config.device = device;
    config.budget_bytes = (rows + 1) * config.block_stride_bytes();
    BlockManager blocks(config);
    const auto pages = blocks.block_table(blocks.allocate_block(rows + 1).value(), 0);

    // 首条请求复用一页只读历史。每条请求独占一页写入本轮 K/V。
    const auto prefix_k = Matrix(kBlockSize, 3, device, kv_dim).to(cache_dtype);
    const auto prefix_v = Matrix(kBlockSize, 5, device, kv_dim).to(cache_dtype);
    const KVBlockTable prefix_page{pages.dtype, {pages.addresses[0]}, pages.device};
    const ModelInput prefix({{kBlockSize, 0, prefix_page, false}}, Tensor({kBlockSize}, Dtype::kInt32, device));
    paged_causal_attention(Matrix(kBlockSize, 7, device, q_dim).to(cache_dtype), prefix_k, prefix_v, heads, prefix, 0);
    std::vector<ModelInputItem> batch;
    batch.reserve(rows);
    for (int i = 0; i < rows; ++i) {
        const auto kv_len = i == 0 ? history : 0;
        KVBlockTable table{pages.dtype, std::vector<void*>(kv_len / kBlockSize, pages.addresses[0]), pages.device};
        table.addresses.push_back(pages.addresses[i + 1]);
        batch.emplace_back(1, kv_len, std::move(table), true);
    }
    const ModelInput input(std::move(batch), Tensor({rows}, Dtype::kInt32, device));

    auto q = Matrix(rows, 7, device, q_dim).to(dtype);
    auto k = Matrix(rows, 11, device, kv_dim).to(dtype);
    const auto v = Matrix(rows, 13, device, kv_dim).to(dtype);
    // 首个头的尾 token 得分为 8，分段合并时必须按全局最大值重新缩放。
    q[0].narrow(0, 0, head_dim).fill_(1.0f);
    k[0].narrow(0, 0, head_dim).fill_(1.0f);
    const auto output = paged_causal_attention(q, k, v, heads, input, 0);
    if (output.dtype() != dtype || output.device() != device || output.shape() != q.shape()) {
        throw std::runtime_error("split KV decode output metadata mismatch");
    }
    return {
        {"dtype", dtype_name(dtype)},
        {"kv_cache_dtype", dtype_name(input.kv_cache_dtype())},
        {"heads", heads},
        {"kv_heads", kv_heads},
        {"head_dim", head_dim},
        {"offsets", input.cu_seqlens_q()},
        {"prefix_repeats", history / kBlockSize},
        {"forward_only", true},
        {"prefix_k", Values(prefix_k)},
        {"prefix_v", Values(prefix_v)},
        {"q", Values(q)},
        {"k", Values(k)},
        {"v", Values(v)},
        {"output", Values(output)},
    };
}

json PagedGPT(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 8, kChannels, kHeads, 2};
    GPT model(config, device);
    InitializeGPT(model, 7);
    const std::vector<std::int32_t> ids{2, 4, 5, 7, 3, 6};
    const Tensor tokens(ids.data(), {static_cast<int>(ids.size())}, Dtype::kInt32, device);
    constexpr auto plane = kBlockSize * kChannels;
    BlockManagerConfig block_manager_config;
    block_manager_config.block_size = kBlockSize;
    block_manager_config.budget_bytes = 3 * AlignBlockSize(device, 2 * config.layers * plane * sizeof(float));
    block_manager_config.num_layers = config.layers;
    block_manager_config.kv_width = kChannels;
    block_manager_config.device = device;
    BlockManager blocks(block_manager_config);
    const auto allocated = blocks.allocate_block(3).value();
    // 逻辑页 0、1 分别写到物理块 2、0，块 1 不参与前向。
    const auto pages = blocks.block_table({allocated[2], allocated[0]}, 0);
    std::vector<float> logits;
    int start = 0;
    for (int count : {4, 1, 1}) {
        const auto chunk = tokens.narrow(0, start, count);
        const ModelInput input({{chunk.numel(), static_cast<std::size_t>(start), pages, start != 0}}, chunk);
        const Tensor output = model.forward(input, false);
        if (output.dtype() != config.dtype || output.device() != device || output.shape() != std::vector<int>{count, config.vocab_size}) {
            throw std::runtime_error("paged GPT logits metadata mismatch");
        }
        const auto rows = Values(output);
        logits.insert(logits.end(), rows.begin(), rows.end());
        start += count;
    }

    json result{{"dtype", dtype_name(config.dtype)}, {"ids", ids}, {"layers", config.layers}, {"logits", logits}};
    for (const auto& [name, weight] : model.named_parameters()) {
        result["weights"][name] = {{"shape", weight.shape().to_vector()}, {"values", Values(weight)}};
    }
    // 每层只导出 6 个有效位置；第二页余下的两个槽位没有写入。
    for (int layer = 0; layer < config.layers; ++layer) {
        for (int kv = 0; kv < 2; ++kv) {
            std::vector<float> values(ids.size() * kChannels);
            const auto offset = (2 * layer + kv) * plane;
            CopyBytes(values.data(), Device::kCPU, static_cast<const float*>(pages.addresses[0]) + offset, device, plane * sizeof(float));
            CopyBytes(values.data() + plane, Device::kCPU, static_cast<const float*>(pages.addresses[1]) + offset, device,
                      (values.size() - plane) * sizeof(float));
            result[(kv == 0 ? "k_" : "v_") + std::to_string(layer)] = values;
        }
    }
    return result;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc != 3) throw std::invalid_argument("expected output file and device");
        const std::string_view device_name = argv[2];
        Device device = Device::kCPU;
        if (device_name == "cuda") {
#ifdef ENABLE_CUDA
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                (status == cudaSuccess && count == 0)) return 77;
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            device = Device::kCUDA;
#else
            return 77;
#endif
        } else if (device_name != "cpu") {
            throw std::invalid_argument("expected cpu or cuda");
        }

        std::ofstream output{std::filesystem::path(argv[1])};
        output.exceptions(std::ios::failbit | std::ios::badbit);
        json result{{"device", device_name}, {"heads", kHeads}, {"channels", kChannels}};
        result["packed_rope"] = PackedRoPE(device, true);
        result["split_rope"] = PackedRoPE(device, false);
        result["packed_rope_bf16"] = PackedRoPE(device, true, Dtype::kBFloat16);
        result["split_rope_bf16"] = PackedRoPE(device, false, Dtype::kBFloat16);
        result["paged_attention"] = PagedAttention(device, kHeads, kHeads, 2);
        result["paged_gqa"] = PagedAttention(device, 9, 3, 1);
        result["paged_gqa_fp16"] = PagedAttention(device, 9, 3, 2, Dtype::kFloat16);
        result["paged_gqa_bf16"] = PagedAttention(device, 9, 3, 2, Dtype::kBFloat16);
        result["paged_gqa_native_fp16"] = PagedAttention(device, 9, 3, 2, Dtype::kFloat16, Dtype::kFloat16);
        result["paged_gqa_native_bf16"] = PagedAttention(device, 9, 3, 2, Dtype::kBFloat16, Dtype::kBFloat16);
        if (device == Device::kCUDA) {
            for (int batch_size : {1, 8, 24}) CheckUniformPrefill64(device, batch_size);
            result["split_kv"] = SplitKVDecode(device, Dtype::kFloat32, 1, 2048);
            result["split_kv_fp16"] = SplitKVDecode(device, Dtype::kFloat16, 2, 128);
            result["split_kv_bf16"] = SplitKVDecode(device, Dtype::kBFloat16, 2, 2048);
            result["split_kv_native_fp16"] = SplitKVDecode(device, Dtype::kFloat16, 15, 16, Dtype::kFloat16);
            result["split_kv_native_bf16"] = SplitKVDecode(device, Dtype::kBFloat16, 2, 2048, Dtype::kBFloat16);
            // 至少 64 个 SM 时，64 × 9 个头各分 4 段刚好用满工作区；SM 更少时优先走单 warp。
            result["split_kv_capacity"] = SplitKVDecode(device, Dtype::kFloat32, 64, 256);
            result["split_kv_over_capacity"] = SplitKVDecode(device, Dtype::kFloat32, 65, 256);
        }
        result["paged_gpt"] = PagedGPT(device);
        output << result << '\n';
        output.close();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
