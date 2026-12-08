#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <yaml-cpp/yaml.h>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config.h"
#include "mini_infer/nn/models/gpt.h"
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

constexpr std::size_t kPageSize = 4;

BlockManager MakeBlockPool(const GPTConfig& config, std::size_t count, Device device) {
    const auto page_bytes = 2 * kPageSize * config.layers * config.channels * dtype_size(Dtype::kFloat32);
    return BlockManager(count * page_bytes, kPageSize, config.layers, config.channels, Dtype::kFloat32, device);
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
              inference.batch_size == 4 && inference.max_new_token == 16,
          "YAML inference options");

    const auto setting = YAML::Load("{scheduler: {batch_size: 1}, generation: {max_new_token: 0}}");
    const auto defaults = InferenceConfig::load_from_yaml(setting);
    Check(defaults.max_seq_len == 1024 && defaults.max_new_token == 0, "inference defaults");
    CheckThrows<std::runtime_error>([&] { ReadYamlConfig(path.string() + ".missing"); }, "missing YAML file");
    CheckThrows<std::invalid_argument>([&] { GetNode(root, "missing"); }, "missing YAML key");
    CheckThrows<std::invalid_argument>([] { GetNode(YAML::Load("[1, 2]"), "setting"); }, "YAML parent must be a mapping");
    CheckThrows<std::invalid_argument>([&] {
        auto invalid = YAML::Clone(setting);
        invalid["scheduler"]["batch_size"] = 0;
        InferenceConfig::load_from_yaml(invalid);
    },
                                       "zero batch size");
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
    request.append_token(5);
    const std::int32_t next[] = {7};
    request.append_tokens({next, 1});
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

    Scheduler scheduler(cache);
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
        CheckIncrementalForward(device);
        CheckBatchDecode(device);
        CheckPagedBatchForward(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
