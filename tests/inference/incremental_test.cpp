#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <yaml-cpp/yaml.h>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config.h"
#include "mini_infer/nn/models/gpt.h"
#include "inference/request.h"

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
    const auto cache_shape = {config.layers, config.context_length, config.channels};
    Tensor full_k(cache_shape, Dtype::kFloat32, device);
    Tensor full_v(cache_shape, Dtype::kFloat32, device);
    Request request({2, 4});
    request.append_token(5);
    const std::int32_t next[] = {7};
    request.append_tokens({next, 1});
    Check(request.prompt_len() == 2 && request.token_ids() == std::vector<std::int32_t>{2, 4, 5, 7}, "request history");
    const Tensor tokens = request.next_input_tokens(4, device);
    const Tensor full = model.forward(ModelInput({ModelInputItem(tokens, 0, full_k, full_v, false)}));

    Tensor incremental_k(cache_shape, Dtype::kFloat32, device);
    Tensor incremental_v(cache_shape, Dtype::kFloat32, device);
    const auto run_step = [&](int count, bool is_decode) {
        const auto kv_len = request.num_computed_tokens();
        const ModelInput input({ModelInputItem(request.next_input_tokens(count, device), kv_len,
                                               incremental_k, incremental_v, is_decode)});
        Check(input.num_input_tokens() == static_cast<std::size_t>(count) &&
                  input.items().front().is_prefill() == !is_decode,
              "scheduled model input");
        const Tensor logits = model.forward(input);
        CheckNear(logits, full.narrow(0, static_cast<int>(kv_len), count), "incremental logits differ from full forward");
        request.mark_tokens_computed(count);
    };
    run_step(2, false);
    run_step(1, true);
    run_step(1, true);
    CheckNear(incremental_k, full_k, "incremental K cache differs from full forward");
    CheckNear(incremental_v, full_v, "incremental V cache differs from full forward");
    Check(request.next_input_tokens(0).empty(), "zero scheduled tokens");
    CheckThrows<std::out_of_range>([&] { request.next_input_tokens(1); }, "request read beyond pending tokens");
    CheckThrows<std::out_of_range>([&] { request.mark_tokens_computed(1); }, "request progress beyond pending tokens");

    CheckThrows<std::invalid_argument>([&] { model.forward(ModelInput({})); }, "empty model input");
    CheckThrows<std::invalid_argument>([&] {
        model.forward(ModelInput({ModelInputItem(tokens.narrow(0, 0, 1), 4, incremental_k, incremental_v, true)}));
    },
                                       "history plus input exceeds model context");
    CheckThrows<std::invalid_argument>([&] {
        ModelInputItem(Tensor({1}, Dtype::kFloat32), 0, full_k, full_v, false);
    },
                                       "model input must contain Int32 token IDs");
}

void CheckBatchDecode(Device device) {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, device, 7);
    const auto shape = {config.layers, config.context_length, config.channels};
    const std::int32_t a[] = {2, 4, 5};
    const std::int32_t b[] = {3, 6};
    const Tensor tokens_a(a, {3}, Dtype::kInt32, device);
    const Tensor tokens_b(b, {2}, Dtype::kInt32, device);
    Tensor key_a(shape, Dtype::kFloat32, device), value_a(shape, Dtype::kFloat32, device);
    Tensor key_b(shape, Dtype::kFloat32, device), value_b(shape, Dtype::kFloat32, device);
    Tensor ref_key_a(shape, Dtype::kFloat32, device), ref_value_a(shape, Dtype::kFloat32, device);
    Tensor ref_key_b(shape, Dtype::kFloat32, device), ref_value_b(shape, Dtype::kFloat32, device);
    const auto expected_a = model.forward(ModelInput({{tokens_a, 0, ref_key_a, ref_value_a, false}}));
    const auto expected_b = model.forward(ModelInput({{tokens_b, 0, ref_key_b, ref_value_b, false}}));
    model.forward(ModelInput({{tokens_a.narrow(0, 0, 2), 0, key_a, value_a, false}}));
    model.forward(ModelInput({{tokens_b.narrow(0, 0, 1), 0, key_b, value_b, false}}));

    const ModelInput batch({{tokens_a.narrow(0, 2, 1), 2, key_a, value_a, true},
                            {tokens_b.narrow(0, 1, 1), 1, key_b, value_b, true}});
    const Tensor logits = model.forward(batch);
    Check(logits.shape() == std::vector<int>{2, 1, config.vocab_size}, "batched logits shape");
    CheckNear(logits[0][0], expected_a[2], "batch decode first sequence");
    CheckNear(logits[1][0], expected_b[1], "batch decode second sequence");
    CheckNear(key_a.narrow(1, 0, 3), ref_key_a.narrow(1, 0, 3), "batch decode first K cache");
    CheckNear(value_a.narrow(1, 0, 3), ref_value_a.narrow(1, 0, 3), "batch decode first V cache");
    CheckNear(key_b.narrow(1, 0, 2), ref_key_b.narrow(1, 0, 2), "batch decode second K cache");
    CheckNear(value_b.narrow(1, 0, 2), ref_value_b.narrow(1, 0, 2), "batch decode second V cache");
    CheckThrows<std::invalid_argument>(
        [&] { model.forward(ModelInput({{tokens_a, 0, key_a, value_a, false},
                                        {tokens_b, 0, key_b, value_b, false}})); },
        "batch requires equal input lengths");
}

void CheckBatchBackward(Device device) {
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT batched(config, device, 7), separate(config, device, 7);
    const auto shape = {config.layers, config.context_length, config.channels};
    const std::int32_t a[] = {1, 4};
    const std::int32_t b[] = {3, 1};
    const Tensor tokens_a(a, {2}, Dtype::kInt32, device);
    const Tensor tokens_b(b, {2}, Dtype::kInt32, device);
    Tensor key_a(shape, Dtype::kFloat32, device), value_a(shape, Dtype::kFloat32, device);
    Tensor key_b(shape, Dtype::kFloat32, device), value_b(shape, Dtype::kFloat32, device);
    const ModelInputItem first(tokens_a, 0, key_a, value_a, false);
    const ModelInputItem second(tokens_b, 0, key_b, value_b, false);
    batched.forward(ModelInput({first, second})).sum().backward();
    separate.forward(ModelInput({first})).sum().backward();
    separate.forward(ModelInput({second})).sum().backward();
    const auto batched_params = batched.parameters();
    const auto separate_params = separate.parameters();
    for (std::size_t i = 0; i < batched_params.size(); ++i) {
        CheckNear(batched_params[i].grad(), separate_params[i].grad(), "batch gradient differs from separate forwards",
                  2e-5f);
    }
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
        CheckBatchBackward(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
