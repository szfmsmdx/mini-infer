#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

#include "io/legacy_checkpoint.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"

namespace mtensor {
namespace {

// 旧文件的五个配置整数从偏移 8 开始。
constexpr std::size_t kConfigOffset = 8;
using Dimensions = std::array<std::int32_t, 5>;
constexpr std::size_t kHeaderSize = kConfigOffset + sizeof(std::int32_t) * 5;

void CheckCheckpointSize(const GPTConfig& config, std::uintmax_t bytes) {
    if (config.vocab_size < 256 ||
        config.context_length <= 0 || config.channels <= 0 ||
        config.channels > std::numeric_limits<int>::max() / 4 ||
        config.heads <= 0 || config.layers <= 0) {
        throw std::runtime_error("Invalid GPT checkpoint dimensions");
    }
    const auto merge_count = static_cast<std::uintmax_t>(config.vocab_size - 256);
    const auto prefix = kHeaderSize + merge_count * 2 * sizeof(std::int32_t);
    const auto channels = static_cast<std::uintmax_t>(config.channels);
    const auto layers = static_cast<std::uintmax_t>(config.layers);
    const auto shared = channels * (static_cast<std::uintmax_t>(config.vocab_size) + 1);
    const auto per_layer = 12 * channels * channels + 2 * channels;

    // 比较文件中实际存放的元素数，乘以层数前先避免溢出。
    if (bytes < prefix || (bytes - prefix) % sizeof(float) != 0) {
        throw std::runtime_error("Invalid GPT checkpoint size");
    }
    const auto count = (bytes - prefix) / sizeof(float);
    if (count < shared || (count - shared) % layers != 0 ||
        (count - shared) / layers != per_layer) {
        throw std::runtime_error("GPT checkpoint size does not match its dimensions");
    }
}

} // namespace

std::unique_ptr<Tokenizer> ReadLegacyTokenizer(const nlohmann::json& checkpoint) {
    const auto merges = checkpoint.at("bpe_merges").get<std::vector<BPETokenizer::Merge>>();
    return std::make_unique<BPETokenizer>(merges);
}

Checkpoint LoadLegacyCheckpoint(const std::filesystem::path& path, Device device) {
    std::ifstream input;
    input.exceptions(std::ios::failbit | std::ios::badbit);
    input.open(path, std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamoff>(input.tellg());
    input.seekg(kConfigOffset);

    Dimensions dims{};
    input.read(reinterpret_cast<char*>(dims.data()), dims.size() * sizeof(dims[0]));
    const GPTConfig config{dims[0], dims[1], dims[2], dims[3], dims[4]};
    CheckCheckpointSize(config, static_cast<std::uintmax_t>(bytes));

    std::vector<BPETokenizer::Merge> merges;
    merges.reserve(config.vocab_size - 256);
    for (int id = 256; id < config.vocab_size; ++id) {
        std::array<std::int32_t, 2> pair{};
        input.read(reinterpret_cast<char*>(pair.data()), 2 * sizeof(std::int32_t));
        merges.emplace_back(pair[0], pair[1]);
    }
    auto tokenizer = std::make_unique<BPETokenizer>(merges);

    NogradNode no_grad;
    auto model = std::make_unique<GPT>(config, device);
    std::vector<float> weights;
    for (Tensor parameter : model->parameters()) {
        weights.resize(parameter.numel());
        input.read(reinterpret_cast<char*>(weights.data()), parameter.nbytes());
        parameter.copy_(Tensor(weights.data(), parameter.shape(), Dtype::kFloat32, device));
    }
    return {std::move(model), std::move(tokenizer)};
}

} // namespace mtensor
