#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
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

namespace {

using namespace mtensor;
using nlohmann::json;

constexpr int kHeads = 2;
constexpr int kChannels = 8;
constexpr std::size_t kBlockSize = 4;

Tensor Matrix(int rows, int seed, Device device) {
    std::vector<float> values(rows * kChannels);
    for (int i = 0; i < rows * kChannels; ++i) values[i] = ((i * seed + 3) % 17 - 8) * 0.125f;
    return Tensor(values.data(), {rows, kChannels}, Dtype::kFloat32, device);
}

std::vector<float> Values(const Tensor& tensor) {
    const Tensor host = tensor.to(Device::kCPU).contiguous();
    const auto* data = static_cast<const float*>(host.data_ptr());
    return {data, data + host.numel()};
}

json PackedRoPE(Device device) {
    Tensor x = Matrix(5, 7, device);
    x.requires_grad_(true);
    const std::vector<int> offsets{0, 2, 5};
    const std::vector<int> positions{5, 0};
    const Tensor upstream = Matrix(5, 9, device);
    const Tensor output = packed_rope(x, kHeads, offsets, positions);
    RunBackward(output, upstream);
    return {{"offsets", offsets}, {"positions", positions}, {"input", Values(x)}, {"upstream", Values(upstream)}, {"output", Values(output)}, {"dx", Values(x.grad())}};
}

json PagedAttention(Device device) {
    const auto page_bytes = 2 * kBlockSize * kChannels * dtype_size(Dtype::kFloat32);
    BlockManager blocks(3 * page_bytes, kBlockSize, 1, kChannels, Dtype::kFloat32, device);
    const auto first = blocks.block_addresses(blocks.allocate_block(2).value(), 0);
    const auto second = blocks.block_addresses(blocks.allocate_block(1).value(), 0);
    const Tensor prefix_k = Matrix(5, 3, device);
    const Tensor prefix_v = Matrix(5, 5, device);
    const ModelInput prefix({{Tensor({5}, Dtype::kInt32, device), 0, first, false}});
    paged_causal_attention(prefix_k, prefix_k, prefix_v, kHeads, prefix, 0);

    const ModelInput input({{Tensor({2}, Dtype::kInt32, device), 5, first, true},
                            {Tensor({3}, Dtype::kInt32, device), 0, second, false}});
    Tensor q = Matrix(5, 7, device), k = Matrix(5, 11, device), v = Matrix(5, 13, device);
    for (auto* tensor : {&q, &k, &v}) tensor->requires_grad_(true);
    const Tensor upstream = Matrix(5, 9, device);
    const Tensor output = paged_causal_attention(q, k, v, kHeads, input, 0);
    RunBackward(output, upstream);
    return {{"offsets", input.cu_seqlens_q()}, {"prefix_k", Values(prefix_k)}, {"prefix_v", Values(prefix_v)}, {"q", Values(q)}, {"k", Values(k)}, {"v", Values(v)}, {"upstream", Values(upstream)}, {"output", Values(output)}, {"dq", Values(q.grad())}, {"dk", Values(k.grad())}, {"dv", Values(v.grad())}};
}

json PagedGPT(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 8, kChannels, kHeads, 2};
    GPT model(config, device, 7);
    const std::vector<std::int32_t> ids{2, 4, 5, 7, 3, 6};
    const Tensor tokens(ids.data(), {static_cast<int>(ids.size())}, Dtype::kInt32, device);
    constexpr auto plane = kBlockSize * kChannels;
    BlockManager blocks(3 * 2 * config.layers * plane * sizeof(float), kBlockSize, config.layers,
                        kChannels, Dtype::kFloat32, device);
    const auto allocated = blocks.allocate_block(3).value();
    // 逻辑页 0、1 分别写到物理块 2、0，块 1 不参与前向。
    const auto pages = blocks.block_addresses({allocated[2], allocated[0]}, 0);
    std::vector<float> logits;
    int start = 0;
    for (int count : {4, 1, 1}) {
        const ModelInput input({{tokens.narrow(0, start, count), static_cast<std::size_t>(start), pages, start != 0}});
        const auto rows = Values(model.forward(input));
        logits.insert(logits.end(), rows.begin(), rows.end());
        start += count;
    }

    json result{{"ids", ids}, {"layers", config.layers}, {"logits", logits}};
    for (const auto& [name, weight] : model.named_parameters()) {
        result["weights"][name] = {{"shape", weight.shape().to_vector()}, {"values", Values(weight)}};
    }
    // 每层只导出 6 个有效位置；第二页余下的两个槽位没有写入。
    for (int layer = 0; layer < config.layers; ++layer) {
        for (int kv = 0; kv < 2; ++kv) {
            std::vector<float> values(ids.size() * kChannels);
            const auto offset = (2 * layer + kv) * plane;
            CopyBytes(values.data(), Device::kCPU, pages[0] + offset, device, plane * sizeof(float));
            CopyBytes(values.data() + plane, Device::kCPU, pages[1] + offset, device,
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
        const json result{{"device", device_name}, {"heads", kHeads}, {"channels", kChannels},
                          {"packed_rope", PackedRoPE(device)}, {"paged_attention", PagedAttention(device)},
                          {"paged_gpt", PagedGPT(device)}};
        output << result << '\n';
        output.close();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
