#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "mini_infer/autograd.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config.h"
#include "mini_infer/models/gpt.h"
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

void CheckNear(const Tensor& actual, const Tensor& expected, const char* message) {
    Check(actual.shape() == expected.shape(), message);
    const Tensor packed_actual = actual.contiguous();
    const Tensor packed_expected = expected.contiguous();
    const auto* a = static_cast<const float*>(packed_actual.data_ptr());
    const auto* b = static_cast<const float*>(packed_expected.data_ptr());
    for (std::size_t i = 0; i < actual.numel(); ++i) {
        Check(std::abs(a[i] - b[i]) <= 2e-6f, message);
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

void CheckIncrementalForward() {
    NogradNode no_grad;
    const GPTConfig config{16, 4, 8, 2, 2};
    GPT model(config, Device::kCPU, 7);
    const auto cache_shape = {config.layers, config.context_length, config.channels};
    Tensor full_k(cache_shape, Dtype::kFloat32);
    Tensor full_v(cache_shape, Dtype::kFloat32);
    Request request({2, 4});
    request.append_token(5);
    const std::int32_t next[] = {7};
    request.append_tokens({next, 1});
    Check(request.prompt_len() == 2 && request.token_ids() == std::vector<std::int32_t>{2, 4, 5, 7}, "request history");
    const Tensor tokens = request.next_input_tokens(4);
    const Tensor full = model.forward(ModelInput({ModelInputItem(tokens, 0, full_k, full_v, false)}));

    Tensor incremental_k(cache_shape, Dtype::kFloat32);
    Tensor incremental_v(cache_shape, Dtype::kFloat32);
    const auto run_step = [&](int count, bool is_decode) {
        const auto kv_len = request.num_computed_tokens();
        const ModelInput input({ModelInputItem(request.next_input_tokens(count), kv_len,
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

} // namespace

int main(int argc, char* argv[]) {
    try {
        Check(argc == 2, "expected path to GPT YAML config");
        CheckConfig(argv[1]);
        CheckIncrementalForward();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
