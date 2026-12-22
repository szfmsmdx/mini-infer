#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/profiler/profiler.h"
#include "cases.h"
#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/cache_config.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/runtime/synchronize.h"
#include "mini_infer/inference/model_input.h"

namespace {

using namespace mtensor;
constexpr Device kDevice = Device::kCUDA;

struct Config {
    std::string name;
    Dtype dtype = Dtype::kFloat32;
    std::vector<int> shape;
    int warmup = 5;
    int repeat = 10;
};

Config LoadConfig(const std::filesystem::path& path) {
    const auto op = GetNode(ReadYamlConfig(path), "operator");
    Config config;
    config.name = GetNode(op, "name").as<std::string>();
    const auto dtype = GetNode(op, "dtype").as<std::string>();
    if (dtype == "bf16")
        config.dtype = Dtype::kBFloat16;
    else if (dtype != "fp32")
        throw std::invalid_argument("operator.dtype must be fp32 or bf16");
    config.shape = GetNode(op, "shape").as<std::vector<int>>();
    for (std::size_t i = 0; i < config.shape.size(); ++i) {
        const bool history = config.name == "paged_causal_attention" && i == 2;
        if (config.shape[i] < (history ? 0 : 1)) {
            throw std::invalid_argument("operator.shape requires positive dimensions except kv_len >= 0");
        }
    }
    if (op["warmup"]) config.warmup = op["warmup"].as<int>();
    if (op["repeat"]) config.repeat = op["repeat"].as<int>();
    if (config.warmup < 0 || config.repeat < 1) {
        throw std::invalid_argument("Expected operator.warmup >= 0 and operator.repeat >= 1");
    }
    return config;
}

template <typename Forward>
void Replay(const Config& config, Forward&& forward) {
    if (config.warmup) {
        profile::Scope range(profile::Tag::Warmup);
        for (int i = 0; i < config.warmup; ++i) forward();
    }
    Synchronize(kDevice);
    for (int i = 0; i < config.repeat; ++i) {
        profile::Scope range(profile::Tag::Measure);
        forward();
    }
    Synchronize(kDevice);
}

int Product(int a, int b) {
    if (a > std::numeric_limits<int>::max() / b) {
        throw std::invalid_argument("Packed shape exceeds the supported dimension range");
    }
    return a * b;
}

Tensor Matrix(int rows, int cols, Dtype dtype, std::mt19937& rng) {
    const auto values = benchmark::Values(rng, static_cast<std::size_t>(rows) * cols);
    return Tensor(values.data(), {rows, cols}, Dtype::kFloat32, kDevice).to(dtype);
}

void PackedRoPE(const Config& config) {
    const auto& shape = config.shape;
    if ((shape.size() != 4 && shape.size() != 5) || shape.back() % 2 != 0) {
        throw std::invalid_argument("packed_rope expects [batch, tokens, heads, (kv_heads), head_dim] with even head_dim");
    }
    const int batch = shape[0], tokens = shape[1], heads = shape[2], head_dim = shape.back();
    std::mt19937 rng(42);
    const int rows = Product(batch, tokens);
    const auto q = Matrix(rows, Product(heads, head_dim), config.dtype, rng);
    std::vector<std::int32_t> positions(rows);
    for (int row = 0; row < rows; ++row) positions[row] = row % tokens;
    const Tensor position_ids(positions.data(), {rows}, Dtype::kInt32, kDevice);
    if (shape.size() == 4) {
        return Replay(config, [&] { return packed_rope(q, heads, position_ids, 10000.0f, /*interleaved=*/false); });
    }
    const auto k = Matrix(rows, Product(shape[3], head_dim), config.dtype, rng);
    Replay(config, [&] { return packed_rope(q, k, heads, position_ids, 10000.0f, /*interleaved=*/false); });
}

void PagedAttention(const Config& config) {
    const auto& shape = config.shape;
    if (shape.size() != 6 || shape[3] % shape[4] != 0) {
        throw std::invalid_argument("paged_causal_attention expects [batch, tokens, kv_len, heads, kv_heads, head_dim]"
                                    " with heads divisible by kv_heads");
    }
    const int batch = shape[0], tokens = shape[1], history = shape[2], heads = shape[3];
    if (history > std::numeric_limits<int>::max() - tokens) {
        throw std::invalid_argument("kv_len + tokens exceeds the supported sequence length");
    }
    const int rows = Product(batch, tokens);
    const int q_width = Product(heads, shape[5]);
    BlockManagerConfig pool;
    pool.device = kDevice;
    pool.block_size = CacheConfig{}.block_size;
    pool.num_layers = 1;
    pool.kv_width = Product(shape[4], shape[5]);
    const auto page_elements = 2 * pool.block_size * pool.kv_width;
    const auto stride = AlignBlockSize(kDevice, page_elements * sizeof(float));
    const auto pages_per_seq = (history + tokens - 1) / pool.block_size + 1;
    const auto count = batch * pages_per_seq;
    if (count > std::numeric_limits<std::size_t>::max() / stride) {
        throw std::invalid_argument("KV cache size exceeds size_t");
    }
    pool.budget_bytes = count * stride;
    BlockManager blocks(pool);

    std::mt19937 rng(42);
    const auto q = Matrix(rows, q_width, config.dtype, rng);
    const auto k = Matrix(rows, pool.kv_width, config.dtype, rng);
    const auto v = Matrix(rows, pool.kv_width, config.dtype, rng);
    std::vector<ModelInputItem> items;
    const Tensor ids({tokens}, Dtype::kInt32, kDevice);
    for (int i = 0; i < batch; ++i) {
        auto pages = blocks.block_addresses(blocks.allocate_block(pages_per_seq).value(), history);
        // 直接填充历史页，避免为长上下文额外跑一次 prefill。每轮只覆盖本轮的新 K/V。
        for (std::size_t j = 0; j * pool.block_size < static_cast<std::size_t>(history); ++j) {
            const auto data = benchmark::Values(rng, page_elements);
            CopyBytes(pages[j], kDevice, data.data(), Device::kCPU, data.size() * sizeof(float));
        }
        items.emplace_back(ids, history, std::move(pages), tokens == 1 && history > 0);
    }
    const ModelInput input(std::move(items));
    Replay(config, [&] { return paged_causal_attention(q, k, v, heads, input, 0); });
}

void Run(const Config& config) {
    NoGradGuard no_grad;
    if (config.name == "packed_rope") return PackedRoPE(config);
    if (config.name == "paged_causal_attention") return PagedAttention(config);
    for (const auto& op : benchmark::kOperators) {
        if (config.name != op.name) continue;
        const bool matrix = op.op == benchmark::Op::Matmul || op.op == benchmark::Op::Linear;
        const auto& shape = config.shape;
        if (shape.size() != (matrix ? 3u : 2u)) {
            throw std::invalid_argument(config.name + (matrix ? " expects [M, K, N]" : " expects [rows, cols]"));
        }
        const benchmark::HostInputs inputs(op.op, shape[0], shape[1], matrix ? shape[2] : shape[1]);
        benchmark::ForwardCase forward(inputs, kDevice, config.dtype);
        return Replay(config, forward);
    }
    throw std::invalid_argument("Unknown operator: " + config.name);
}

} // namespace

int main(int argc, char** argv) {
    try {
        mtensor::profile::Initialize();
        if (argc != 3 || std::string_view(argv[1]) != "--config") {
            throw std::invalid_argument("Usage: profile_ops --config <profile.yaml>");
        }
        const auto config = LoadConfig(std::filesystem::u8path(argv[2]));
        Run(config);
        std::cout << config.name << " dtype=" << dtype_name(config.dtype)
                  << " warmup=" << config.warmup << " repeat=" << config.repeat << '\n';
    } catch (const std::exception& error) {
        std::cerr << "profile_ops: " << error.what() << '\n';
        return 1;
    }
}
