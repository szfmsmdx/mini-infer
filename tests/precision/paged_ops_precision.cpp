#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <nlohmann/json.hpp>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "inference/block_manager.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"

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
    const Tensor host = tensor.to(Device::kCPU).contiguous();
    const auto* data = static_cast<const float*>(host.data_ptr());
    return {data, data + host.numel()};
}

json PackedRoPE(Device device, bool interleaved = true) {
    Tensor x = Matrix(5, 7, device);
    x.requires_grad_(true);
    const std::vector<int> offsets{0, 2, 5};
    const std::vector<int> positions{5, 0};
    const Tensor upstream = Matrix(5, 9, device);
    const Tensor output = packed_rope(x, kHeads, offsets, positions, 10000.0f, interleaved);
    RunBackward(output, upstream);
    return {{"interleaved", interleaved}, {"offsets", offsets}, {"positions", positions}, {"input", Values(x)}, {"upstream", Values(upstream)}, {"output", Values(output)}, {"dx", Values(x.grad())}};
}

json PagedAttention(Device device, int heads, int kv_heads, int decode_rows) {
    constexpr int head_dim = kChannels / kHeads;
    const int q_dim = heads * head_dim, kv_dim = kv_heads * head_dim;
    const auto page_bytes = 2 * kBlockSize * kv_dim * dtype_size(Dtype::kFloat32);
    BlockManager blocks(3 * page_bytes, kBlockSize, 1, kv_dim, Dtype::kFloat32, device);
    const auto first = blocks.block_addresses(blocks.allocate_block(2).value(), 0);
    const auto second = blocks.block_addresses(blocks.allocate_block(1).value(), 0);
    const Tensor prefix_k = Matrix(5, 3, device, kv_dim);
    const Tensor prefix_v = Matrix(5, 5, device, kv_dim);
    const ModelInput prefix({{Tensor({5}, Dtype::kInt32, device), 0, first, false}});
    paged_causal_attention(Matrix(5, 3, device, q_dim), prefix_k, prefix_v, heads, prefix, 0);

    const ModelInput input({{Tensor({decode_rows}, Dtype::kInt32, device), 5, first, true},
                            {Tensor({3}, Dtype::kInt32, device), 0, second, false}});
    const int rows = decode_rows + 3;
    auto q = Matrix(rows, 7, device, q_dim), k = Matrix(rows, 11, device, kv_dim), v = Matrix(rows, 13, device, kv_dim);
    for (auto* tensor : {&q, &k, &v}) tensor->requires_grad_(true);
    const Tensor upstream = Matrix(rows, 9, device, q_dim);
    const Tensor output = paged_causal_attention(q, k, v, heads, input, 0);
    RunBackward(output, upstream);
    return {{"heads", heads}, {"kv_heads", kv_heads}, {"head_dim", head_dim}, {"offsets", input.cu_seqlens_q()}, {"prefix_k", Values(prefix_k)}, {"prefix_v", Values(prefix_v)}, {"q", Values(q)}, {"k", Values(k)}, {"v", Values(v)}, {"upstream", Values(upstream)}, {"output", Values(output)}, {"dq", Values(q.grad())}, {"dk", Values(k.grad())}, {"dv", Values(v.grad())}};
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
                          {"packed_rope", PackedRoPE(device)}, {"split_rope", PackedRoPE(device, false)},
                          {"paged_attention", PagedAttention(device, kHeads, kHeads, 2)},
                          {"paged_gqa", PagedAttention(device, 9, 3, 1)}};
        output << result << '\n';
        output.close();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
