#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#ifdef GPT_CHECKPOINT_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/core/runtime/memory_pool.h"
#include "mini_infer/inference/engine.h"
#include "mini_infer/io/model_loader.h"
#include "mini_infer/io/tokenizer_loader.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/nn/models/llama.h"
#include "mini_infer/ops/loss_fn.h"
#include "mini_infer/optim/adam.h"
#include "core/runtime/cpu_info.h"
#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "inference/worker.h"
#include "../tokenizer/gpt2_fixture.h"
#include "weight_init_fixture.h"

namespace {

using namespace mtensor;
namespace fs = std::filesystem;

#ifdef GPT_CHECKPOINT_TEST_CUDA
constexpr Device kLoadDevice = Device::kCUDA;
#else
constexpr Device kLoadDevice = Device::kCPU;
#endif

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void CheckTensor(const Tensor& actual, const Tensor& expected, const char* message) {
    Check(actual.shape() == expected.shape() && actual.dtype() == Dtype::kFloat32 &&
              actual.device() == Device::kCPU,
          message);
    Check(std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0, message);
}

void CheckInitialParameters(const GPT& model, std::uint32_t seed) {
    const auto& config = model.config();
    const auto parameters = static_cast<const Module&>(model).parameters();
    Check(parameters.size() == 8u * config.layers + 2u, "GPT parameter count");

    // 核对相同 seed 下各参数的初始值，尤其是形状相同的 Q/K/V。
    std::mt19937 rng(seed);
    std::size_t next = 0;
    const auto check = [&](const std::vector<int>& shape, float stddev, const char* message) {
        std::size_t count = 1;
        for (int dimension : shape) count *= dimension;
        std::vector<float> expected(count, 1.0f);
        if (stddev > 0.0f) {
            std::normal_distribution<float> normal(0.0f, stddev);
            for (float& value : expected) value = normal(rng);
        }
        const Tensor& actual = parameters[next++];
        Check(actual.requires_grad(), "GPT parameter must retain gradients");
        CheckTensor(actual, Tensor(expected.data(), shape, Dtype::kFloat32), message);
    };

    constexpr float regular = 0.02f;
    const float residual = regular / std::sqrt(2.0f * config.layers);
    const int c = config.channels;
    check({config.vocab_size, c}, regular, "GPT token embedding");
    for (int i = 0; i < config.layers; ++i) {
        check({c}, 0.0f, "GPT attention norm");
        check({c, c}, regular, "GPT Q weights");
        check({c, c}, regular, "GPT K weights");
        check({c, c}, regular, "GPT V weights");
        check({c, c}, residual, "GPT attention projection");
        check({c}, 0.0f, "GPT MLP norm");
        check({4 * c, c}, regular, "GPT MLP expand");
        check({c, 4 * c}, residual, "GPT MLP contract");
    }
    check({c}, 0.0f, "GPT final norm");
}

void CheckModuleTraversal(const Model& model) {
    const auto& children = model.named_children();
    Check(children.size() == static_cast<std::size_t>(model.config().layers) + 2,
          "GPT must enumerate only its direct children");
    Check(children.front().first == "token_embedding" && children[1].first == "decoder_0" &&
              children.back().first == "final_norm",
          "GPT child registration order");

    const auto& decoder_children = children[1].second->named_children();
    Check(decoder_children.size() == 8 && decoder_children[1].first == "q",
          "Decoder child registration order");
    const Module& q = *decoder_children[1].second;
    Check(q.named_children().empty(), "Linear weight is a parameter, not a child module");
    const auto q_params = q.parameters();
    Check(q_params.size() == 1, "Linear without bias has only one parameter");

    const auto parameters = model.parameters();
    Check(parameters.size() == 8u * model.config().layers + 2u, "GPT recursive parameter count");
    Check(parameters[2].data_ptr() == q_params.front().data_ptr(),
          "Recursive traversal must return the original child weight");

    std::ostringstream linear_out;
    q.print(linear_out);
    Check(linear_out.str() == "Linear\n", "Standalone module print must use its own name");

    std::ostringstream out;
    model.print(out);
    const auto description = out.str();
    Check(description.find("GPT\n  token_embedding: Embedding\n") == 0 &&
              description.find("\n  decoder_0: SimpleDecoderLayer\n") != std::string::npos &&
              description.find("\n    q: Linear\n") != std::string::npos &&
              description.find("weight") == std::string::npos,
          "Model print must show the module tree without its weights");
}

void ExpectError(const std::string& expected, const std::function<void()>& action) {
    try {
        action();
    } catch (const std::exception& error) {
        if (error.what() == expected) return;
        throw;
    }
    throw std::runtime_error("Expected rejection: " + expected);
}

void CheckConfigDispatch(const fs::path& path) {
    GPTConfig gpt{16, 8, 12, 3, 1};
    const ModelConfig& base = gpt;
    Check(base.kv_width() == 12, "GPT uses the full hidden width for KV");
    auto gpt_fields = gpt.to_json();
    gpt_fields["eos_token_id"] = 0;
    const auto gpt_eos = GPTConfig::load_from_json(gpt_fields);
    Check(gpt_eos.eos_token_ids == std::vector<std::int32_t>{0} && gpt_eos.to_json()["eos_token_id"] == 0,
          "a scalar EOS, including ID zero, survives a GPT config round trip");
    nlohmann::json fields{
        {"model_type", "llama"}, {"vocab_size", 49152}, {"hidden_size", 960}, {"intermediate_size", 2560}, {"max_position_embeddings", 8192}, {"num_hidden_layers", 32}, {"num_attention_heads", 15}, {"num_key_value_heads", 5}, {"rope_theta", 100000.0}, {"rms_norm_eps", 1e-5}, {"tie_word_embeddings", true}};
    fields["eos_token_id"] = {2, 7};
    std::ofstream(path) << fields;
    const auto config = LoadModelConfig(path);
    const auto& llama = dynamic_cast<const LlamaConfig&>(*config);
    Check(llama.channels == 960 && llama.context_length == 8192 && llama.layers == 32 && llama.heads == 15 &&
              llama.num_key_value_heads == 5 && llama.intermediate_size == 2560 && llama.vocab_size == 49152 &&
              llama.rope_theta == 100000.0f && llama.rms_norm_eps == 1e-5f && llama.tie_word_embeddings,
          "Llama fields must come from the HF config");
    SaveModelConfig(path, *config);
    const auto saved = LoadModelConfig(path);
    Check(SamplingConfig::load_from_model(*saved).eos_token_ids == std::vector<std::int32_t>{2, 7},
          "without a generation config, sampling uses the saved Llama EOS list");
    const auto generation_path = path.parent_path() / "generation_config.json";
    std::ofstream(generation_path) << R"({"eos_token_id":3})";
    Check(SamplingConfig::load_from_model(*saved).eos_token_ids == std::vector<std::int32_t>{3},
          "generation EOS replaces rather than extends the model defaults");
    std::ofstream(generation_path) << "{}";
    Check(SamplingConfig::load_from_model(*saved).eos_token_ids == llama.eos_token_ids,
          "a generation config without EOS keeps the model defaults");
    fs::remove(generation_path);
    Check(saved->kv_width() == 320, "Llama config round trip");
    for (const char* key : {"type", "rope_type"}) {
        fields["rope_scaling"] = {{key, "linear"}, {"factor", 2.0}};
        std::ofstream(path) << fields;
        ExpectError("Llama only supports default RoPE scaling", [&] { (void)LoadModelConfig(path); });
        fields["rope_scaling"] = {{key, "default"}};
        std::ofstream(path) << fields;
        Check(LoadModelConfig(path)->to_json().at("rope_theta") == llama.rope_theta, "explicit default RoPE");
    }
    fields["rope_scaling"] = nullptr;
    std::ofstream(path) << fields;
    Check(LoadModelConfig(path)->to_json().at("rope_theta") == llama.rope_theta, "null RoPE scaling");
    fields["model_type"] = "unknown";
    std::ofstream(path) << fields;
    ExpectError("Unsupported model: unknown", [&] { (void)LoadModelConfig(path); });
    ExpectError("Unsupported model: unknown", [&] { (void)LoadModel(path, Device::kCPU); });
}

void CheckLlamaTrainingStep(const ModelConfig& config, const InferenceConfig& inference_config,
                            const Tensor& input_ids, const Tensor& targets) {
    auto model = LoadCausalLM(config, kLoadDevice);
    model->to_(Dtype::kFloat32);
    const auto parameters = model->parameters();
    Adam optimizer(parameters);
    const auto before = parameters.front().detach().clone();

    // 训练副本已转为 FP32，按转换后的类型建池，不能沿用 BF16 推理页。
    BlockManagerConfig pool(inference_config, model->config(), 0);
    pool.budget_bytes = pool.block_stride_bytes();
    BlockManager blocks(pool);
    const auto pages = blocks.block_table(blocks.allocate_block(1).value(), 0);
    const ModelInput input({{input_ids.numel(), 0, pages, false}}, input_ids);
    auto loss = cross_entropy(model->forward(input, false), targets);
    const auto host_loss = loss.detach().to(Device::kCPU);
    Check(std::isfinite(*static_cast<const float*>(host_loss.data_ptr())), "Converted Llama training loss must be finite");
    loss.backward();
    for (const auto& parameter : parameters) {
        const auto grad = parameter.grad();
        Check(!grad.empty() && grad.dtype() == Dtype::kFloat32 && grad.device() == kLoadDevice,
              "Llama backward must reach every converted parameter");
    }

    optimizer.step();
    const auto delta = parameters.front().detach() - before;
    const auto squared_norm = (delta * delta).sum().to(Device::kCPU);
    const auto change = *static_cast<const float*>(squared_norm.data_ptr());
    Check(std::isfinite(change) && change > 0.0f, "Adam must update the tied Llama embedding");
}

void CheckLlama(const fs::path& directory, bool tied, Dtype dtype = Dtype::kFloat32) {
    // 显式 head_dim = 4，不等于 hidden_size / heads = 6。
    const auto config = LlamaConfig::load_from_json({{"vocab_size", 16}, {"max_position_embeddings", 12}, {"hidden_size", 24}, {"num_hidden_layers", 2}, {"num_attention_heads", 4}, {"head_dim", 4}, {"num_key_value_heads", 2}, {"intermediate_size", 32}, {"tie_word_embeddings", tied}, {"torch_dtype", dtype_name(dtype)}});
    Check(config.kv_width() == 8, "Llama must preserve explicit head dimensions");
    Llama model(config, kLoadDevice);
    InitializeLlama(model);
    const auto params = model.named_parameters();
    for (const auto& parameter : params) {
        Check(parameter.second.dtype() == dtype, "Llama parameter dtype differs from config");
    }
    const auto has_weight = [&](const char* name, const std::vector<int>& shape) {
        return std::any_of(params.begin(), params.end(), [&](const auto& p) {
            return p.first == name && p.second.shape() == shape;
        });
    };
    Check(has_weight("model.layers.1.self_attn.k_proj.weight", {8, 24}) &&
              has_weight("model.layers.1.self_attn.q_proj.weight", {16, 24}),
          "GQA projection dimensions");
    Check(has_weight("model.layers.0.mlp.gate_proj.weight", {32, 24}), "Llama SwiGLU gate");
    Check(has_weight("lm_head.weight", {16, 24}) == !tied, "Tied head must reuse the embedding");
    model.save(directory);
    auto restored = LoadModel(directory, kLoadDevice);
    auto& llama = dynamic_cast<Llama&>(*restored);

    constexpr int block_size = 4;
    const auto page_bytes = 2 * config.layers * block_size * config.num_key_value_heads * config.head_dim * dtype_size(dtype);
    const auto page_allocation = AlignBlockSize(kLoadDevice, page_bytes);
    InferenceConfig inference_config;
    inference_config.device = kLoadDevice;
    inference_config.scheduler_config.max_batch_size = 1;
    inference_config.cache_config.block_size = block_size;
    const BlockManagerConfig block_manager_config(inference_config, config, 4 * page_allocation);
    Check(block_manager_config.kv_width == 8, "GQA KV width uses the model's KV heads and explicit head dimension");
    BlockManager blocks(block_manager_config);
    const auto full_pages = blocks.block_table(blocks.allocate_block(2).value(), 0);
    const auto split_pages = blocks.block_table(blocks.allocate_block(2).value(), 0);
    const std::int32_t ids[] = {1, 7, 2, 5, 3};
    const Tensor tokens(ids, {5}, Dtype::kInt32, kLoadDevice);
    const auto input = [&](int start, int count, const KVBlockTable& pages) {
        const auto chunk = tokens.narrow(0, start, count);
        return ModelInput({{chunk.numel(), static_cast<std::size_t>(start), pages, start != 0}}, chunk);
    };
    const auto model_config = LoadModelConfig(directory / "config.json");
    if (dtype == Dtype::kBFloat16) {
        // 用同一段 token 错开一位做下一词预测，训练副本不影响后面的推理对照。
        CheckLlamaTrainingStep(*model_config, inference_config, tokens.narrow(0, 0, 4), tokens.narrow(0, 1, 4));
    }

    Tensor direct({1, config.vocab_size}, Dtype::kFloat32, kLoadDevice);
    ExpectError("forward: logits_out requires NoGradGuard", [&] {
        (void)llama.forward(input(0, 5, split_pages), true, &direct);
    });
    NoGradGuard no_grad;
    const Tensor logits = model.forward(input(0, 5, full_pages), false);
    Check(logits.dtype() == dtype, "Llama logits dtype differs from config");
    const Tensor full = logits.to(Dtype::kFloat32).to(Device::kCPU);
    const Tensor last_logits = llama.forward(input(0, 5, split_pages), true);
    Check(last_logits.shape() == std::vector<int>{1, config.vocab_size} && last_logits.dtype() == dtype,
          "Llama last-token logits must retain the batch dimension and model dtype");
    CheckTensor(last_logits.to(Dtype::kFloat32).to(Device::kCPU), full.narrow(0, 4, 1),
                "Llama last-token projection differs from full prefill");
    const auto projected = llama.forward(input(0, 5, split_pages), true, &direct);
    Check(projected.data_ptr() == direct.data_ptr(), "Llama must return the supplied logits buffer");
    CheckTensor(direct.to(dtype).to(Dtype::kFloat32).to(Device::kCPU), full.narrow(0, 4, 1),
                "Rounding the direct Llama projection must recover the original logits");
    const Tensor prefix = llama.forward(input(0, 4, split_pages), false).to(Dtype::kFloat32).to(Device::kCPU);
    const Tensor decode = llama.forward(input(4, 1, split_pages), false).to(Dtype::kFloat32).to(Device::kCPU);
    Check(full.shape() == std::vector<int>{5, 16}, "Llama logits shape");
    for (int row = 0; row < 5; ++row) {
        const auto* actual = row < 4 ? static_cast<const float*>(prefix.data_ptr()) + row * 16
                                     : static_cast<const float*>(decode.data_ptr());
        const auto* expected = static_cast<const float*>(full.data_ptr()) + row * 16;
        for (int col = 0; col < 16; ++col)
            Check(std::abs(actual[col] - expected[col]) <= 2e-5f, "Llama loaded prefill/decode differs from full forward");
    }

    // 以 2.5 个 GQA 页为目标，给两次设备内存采样之间的波动留出余量。
    inference_config.cache_config.kv_cache_ratio = 2.5 * page_allocation / AvailableDeviceMemoryBytes(kLoadDevice);
    Engine engine(inference_config, *model_config);
    const auto id = engine.submit({1, 7, 2, 5, 3}, 2).req_id.value();
    const auto first = engine.step();
    const auto direct_host = direct.to(Device::kCPU);
    const auto* last = static_cast<const float*>(direct_host.data_ptr());
    Check(first.size() == 1 && first.front().req_id == id &&
              first.front().token_id == std::max_element(last, last + 16) - last,
          "Llama Engine prefill");
    const auto second = engine.step();
    Check(second.size() == 1 && !engine.has_unfinished_requests(), "Llama Engine decode");

    // 每轮预算为 2，小于 chunk_size 和上下文长度。第三轮才采样首个 token。
    auto chunk_config = inference_config;
    chunk_config.scheduler_config = {1, 2, 3};
    Engine chunked(chunk_config, *model_config);
    const auto chunk_id = chunked.submit({1, 7, 2, 5, 3}, 2).req_id.value();
    for (int i = 0; i < 2; ++i) {
        const auto step = chunked.step();
        Check(step.size() == 1 && step[0].req_id == chunk_id && step[0].status == RequestStatus::kRunning &&
                  !step[0].token_id,
              "intermediate prefill chunks must not sample");
    }
    const auto chunk_prefill = chunked.step();
    const auto chunk_decode = chunked.step();
    Check(chunk_prefill.size() == 1 && chunk_prefill[0].token_id == first[0].token_id &&
              chunk_decode.size() == 1 && chunk_decode[0].token_id == second[0].token_id &&
              !chunked.has_unfinished_requests(),
          "Llama chunked prefill and decode must match one-shot generation");

    const auto cancelled = engine.submit({1, 7, 2, 5, 3}, 2).req_id.value();
    Check(engine.step().size() == 1, "Llama prefill before cancel");
    engine.cancel(cancelled);
    Check(!engine.has_unfinished_requests(), "Cancelled Llama request still running");
    const auto next = engine.submit({5, 2, 4, 3, 1}, 1).req_id.value();
    const auto reused = engine.step();
    Check(reused.size() == 1 && reused.front().req_id == next, "Llama KV pages not reusable after cancel");

    if (!tied) {
        // 两条 9-token 请求只有共享前两个满块，才能在 12-token 预算内同轮完成 prefill（9 + 1）。
        inference_config.scheduler_config = {2, 12};
        inference_config.cache_config.kv_cache_ratio = 8.0 * page_allocation / AvailableDeviceMemoryBytes(kLoadDevice);
        Engine batch(inference_config, *model_config);
        Engine single_a(inference_config, *model_config);
        Engine single_b(inference_config, *model_config);
        const std::vector<std::int32_t> a{1, 2, 3, 4, 5, 6, 7, 8, 9};
        const std::vector<std::int32_t> b{1, 2, 3, 4, 5, 6, 7, 8, 10};
        const auto a_id = batch.submit(a, 2).req_id.value();
        const auto b_id = batch.submit(b, 2).req_id.value();
        single_a.submit(a, 2);
        single_b.submit(b, 2);
        for (int i = 0; i < 2; ++i) {
            const auto step = batch.step();
            const auto expected_a = single_a.step().at(0).token_id.value();
            const auto expected_b = single_b.step().at(0).token_id.value();
            Check(step.size() == 2 && step[0].req_id == a_id && step[0].token_id == expected_a &&
                      step[1].req_id == b_id && step[1].token_id == expected_b,
                  "Llama shared prefill and decode must match independent runs");
        }
    }

    if (tied && dtype == Dtype::kFloat32) {
        // 用上面实际采出的 ID 作第二个 EOS，验证模型采样到 Engine 回流的完整路径。
        const auto eos = first.front().token_id.value();
        std::ofstream(directory / "generation_config.json") << nlohmann::json{{"eos_token_id", {(eos + 1) % 16, eos}}};
        // Engine 拿到的是已解析的配置；即使移开 config.json，也能初始化并读出权重。
        fs::rename(directory / "config.json", directory / "saved-config.json");
        Engine eos_engine(inference_config, *model_config);
        fs::rename(directory / "saved-config.json", directory / "config.json");
        const auto req_id = eos_engine.submit({1, 7, 2, 5, 3}, 2).req_id.value();
        const auto step = eos_engine.step();
        Check(step.size() == 1 && step[0].req_id == req_id && step[0].status == RequestStatus::kSuccess &&
                  !step[0].token_id && !eos_engine.has_unfinished_requests(),
              "prefill EOS stops before the first decode");

        inference_config.ignore_eos = true;
        Engine fixed_length(inference_config, *model_config);
        const auto fixed_id = fixed_length.submit({1, 7, 2, 5, 3}, 2).req_id.value();
        const auto prefill = fixed_length.step();
        Check(prefill.size() == 1 && prefill[0].req_id == fixed_id && prefill[0].status == RequestStatus::kRunning &&
                  prefill[0].token_id == eos,
              "ignore_eos returns the sampled EOS and continues decoding");
        const auto last_step = fixed_length.step();
        Check(last_step.size() == 1 && last_step[0].req_id == fixed_id && last_step[0].token_id &&
                  last_step[0].status == RequestStatus::kSuccess && !fixed_length.has_unfinished_requests(),
              "ignore_eos still enforces the generation limit");
    }

    if (dtype == Dtype::kBFloat16) {
        Module& module = llama;
        const auto& owned_config = restored->config();
        Check(owned_config.dtype == dtype && &owned_config != &model.config(),
              "Each loaded Llama must own its checkpoint config");
        module.to_(Device::kCPU, Dtype::kFloat32);
        Check(module.dtype() == Dtype::kFloat32 && owned_config.dtype == Dtype::kFloat32 &&
                  &owned_config == &llama.config(),
              "Module conversion must update the existing Llama config in place");
        const auto weights = module.parameters();
        for (const auto& weight : weights) {
            Check(weight.device() == Device::kCPU && weight.dtype() == Dtype::kFloat32, "Llama parameter conversion");
        }
        CheckTensor(weights.front(), params.front().second.to(Device::kCPU).to(Dtype::kFloat32),
                    "Llama BF16 embedding converted to FP32");

        module.to_(kLoadDevice);
        BlockManagerConfig fp32_config(inference_config, owned_config, 0);
        fp32_config.budget_bytes = 2 * fp32_config.block_stride_bytes();
        BlockManager fp32_blocks(fp32_config);
        const auto fp32_pages = fp32_blocks.block_table(fp32_blocks.allocate_block(2).value(), 0);
        const auto converted = llama.forward(input(0, 5, fp32_pages), false);
        Check(converted.device() == kLoadDevice && converted.dtype() == Dtype::kFloat32, "Converted Llama forward");
        llama.save(directory / "fp32");
        const auto reloaded = LoadModel(directory / "fp32", kLoadDevice);
        Check(reloaded->config().dtype == Dtype::kFloat32, "Saved Llama dtype");
        const auto replay = dynamic_cast<Llama&>(*reloaded).forward(input(0, 5, fp32_pages), false);
        CheckTensor(replay.to(Device::kCPU), converted.to(Device::kCPU), "Converted Llama checkpoint logits");

        module.to_(Dtype::kBFloat16);
        Check(owned_config.dtype == dtype, "Llama config reference must follow dtype-only conversion");
        const auto round_trip = llama.forward(input(0, 5, full_pages), false);
        Check(round_trip.dtype() == dtype && round_trip.device() == kLoadDevice, "Llama dtype-only conversion");
        CheckTensor(round_trip.to(Dtype::kFloat32).to(Device::kCPU), full, "Llama BF16 round trip logits");
    }
}

void CheckOfflineBatch(const fs::path& config_path, int vocab_size) {
    const std::vector<std::int32_t> a{2, 3};
    const std::vector<std::int32_t> b{7, 11, 13, 17, 19};
    const auto run_single = [&](const std::vector<std::int32_t>& prompt, int expected_steps) {
        auto engine = StartEngine(config_path);
        auto execution_env = engine.execution_scope();
        const auto id = engine.submit(prompt, 3).req_id.value();
        std::vector<std::int32_t> tokens;
        for (int i = 0; i < expected_steps; ++i) {
            const auto step = engine.step();
            Check(step.size() == 1 && step[0].req_id == id, "single-request Engine token ownership");
            tokens.push_back(step[0].token_id.value());
        }
        Check(!engine.has_unfinished_requests(), "single request stopped at the wrong length");
        return tokens;
    };
    const auto expected_a = run_single(a, 3);
    const auto expected_b = run_single(b, 1); // 上下文为 6，B 的 prompt 已占 5 个位置。
    Check(!ScopedEnvironment::is_active(kLoadDevice), "offline loop did not restore the caller environment");

    auto engine = StartEngine(config_path);
    const auto submitted = engine.submit(a, 3);
    Check(submitted.status == RequestStatus::kWaiting && !submitted.token_id, "submitted A must be Waiting");
    const auto a_id = submitted.req_id.value();
    const auto first = engine.step();
    Check(!ScopedEnvironment::is_active(kLoadDevice), "bare step changed the caller environment");
    Check(first.size() == 1 && first[0].req_id == a_id && first[0].token_id == expected_a[0], "first A token");
    const auto b_id = engine.submit(b, 3).req_id.value();
    const auto mixed = engine.step(); // A decode 与 B prefill 在同一轮执行。
    Check(a_id != b_id && mixed.size() == 2, "both requests must run in the mixed step");
    Check(mixed[0].req_id == a_id && mixed[0].status == RequestStatus::kRunning && mixed[0].token_id == expected_a[1],
          "A continues decoding in the mixed batch");
    Check(mixed[1].req_id == b_id && mixed[1].status == RequestStatus::kSuccess && mixed[1].token_id == expected_b[0],
          "B returns its last token with Success in the same batch");
    const auto last = engine.step();
    Check(last.size() == 1 && last[0].req_id == a_id && last[0].token_id == expected_a[2], "only A should remain");
    Check(!engine.has_unfinished_requests() && engine.step().empty(), "completed Engine must be idle");

    // 两条请求符合序列数上限，但 4 + 4 超出单轮的 6-token 预算。
    const auto c_id = engine.submit({1, 2, 3, 4}, 1).req_id.value();
    const auto d_id = engine.submit({5, 6, 7, 8}, 1).req_id.value();
    for (const auto id : {c_id, d_id}) {
        const auto step = engine.step();
        Check(step.size() == 1 && step.front().req_id == id, "Engine must pass the YAML token budget to the scheduler");
    }

    const auto p = engine.submit({2}, 0).req_id.value();
    const auto q = engine.submit({3}, 0).req_id.value();
    const auto waiting_id = engine.submit(a, 1).req_id.value();
    const auto prefill_only = engine.step();
    Check(prefill_only.size() == 2 && prefill_only[0].req_id == p && prefill_only[1].req_id == q &&
              prefill_only[0].status == RequestStatus::kSuccess && prefill_only[1].status == RequestStatus::kSuccess &&
              !prefill_only[0].token_id && !prefill_only[1].token_id && engine.has_unfinished_requests(),
          "a prefill-only batch completes both requests without tokens and leaves the third waiting");
    const auto resumed = engine.step();
    Check(resumed.size() == 1 && resumed[0].req_id == waiting_id && resumed[0].token_id == expected_a[0] &&
              !engine.has_unfinished_requests(),
          "waiting request must finish after the tokenless batch");

    const auto active_id = engine.submit(a, 3).req_id.value();
    const auto started = engine.step();
    Check(started.size() == 1 && started[0].req_id == active_id, "request must be active before cancellation");
    const auto skipped_id = engine.submit(b, 1).req_id.value();
    const auto survivor_id = engine.submit(a, 1).req_id.value();
    const auto active_cancel = engine.cancel(active_id);
    const auto waiting_cancel = engine.cancel(skipped_id);
    Check(active_cancel && active_cancel->status == RequestStatus::kCancelled && active_cancel->req_id == active_id &&
              waiting_cancel && waiting_cancel->status == RequestStatus::kCancelled && waiting_cancel->req_id == skipped_id &&
              !engine.cancel(active_id),
          "cancel reports each request only once");
    const auto survivor = engine.step();
    Check(survivor.size() == 1 && survivor[0].req_id == survivor_id && survivor[0].token_id == expected_a[0] &&
              !engine.has_unfinished_requests(),
          "only the uncancelled request should produce its expected token");

    for (const auto& prompt : std::vector<std::vector<std::int32_t>>{{}, {-1}, {vocab_size}, std::vector<std::int32_t>(7, 0)}) {
        const auto rejected = engine.submit(prompt, 1);
        Check(rejected.status == RequestStatus::kError && !rejected.req_id && !rejected.error_message.empty() &&
                  !engine.has_unfinished_requests(),
              "invalid prompt returns a reason without entering the queue");
    }

    // B 先结束，run 仍按提交顺序返回。只做 prefill 的请求也要有终态。
    const auto long_id = engine.submit(a, 3).req_id.value();
    const auto short_id = engine.submit(b, 3).req_id.value();
    const auto prefill_id = engine.submit({2}, 0).req_id.value();
    const auto results = engine.run();
    Check(results.size() == 3 && results[0].req_id == long_id && results[1].req_id == short_id &&
              results[2].req_id == prefill_id,
          "run must return one result per request in submission order");
    for (const auto& result : results) {
        Check(result.status == RequestStatus::kSuccess && result.error_message.empty(), "unexpected run status");
    }
    Check(results[0].token_ids == expected_a && results[1].token_ids == expected_b && results[2].token_ids.empty(),
          "run must collect the same tokens as step");
    Check(!ScopedEnvironment::is_active(kLoadDevice), "run did not restore the caller environment");
    Check(!engine.has_unfinished_requests() && engine.run().empty(), "idle run must not replay results");

    const auto partial_id = engine.submit(a, 3).req_id.value();
    Check(engine.step().at(0).token_id == expected_a[0], "first token before run");
    const auto remaining = engine.run();
    Check(remaining.size() == 1 && remaining[0].req_id == partial_id &&
              remaining[0].token_ids == std::vector<std::int32_t>{expected_a[1], expected_a[2]},
          "run must not repeat tokens returned by step");
}

void CheckEngineTokenBudget(const ModelConfig& model_config, double kv_cache_ratio) {
    InferenceConfig inference_config;
    inference_config.device = kLoadDevice;
    inference_config.cache_config.block_size = 4;
    inference_config.cache_config.kv_cache_ratio = kv_cache_ratio;
    inference_config.scheduler_config.max_batch_size = 2;
    const auto context = static_cast<std::size_t>(model_config.context_length);

    // 分别让配置和模型决定有效上限。抢占后丢失全部前缀时也要能重算整条序列。
    for (const auto max_seq_len : {context - 1, context + 1}) {
        const auto limit = std::min(max_seq_len, context);
        inference_config.max_seq_len = max_seq_len;
        inference_config.scheduler_config.max_batched_tokens = limit - 1;
        ExpectError("max_batched_tokens must be at least max_seq_len", [&] { Engine engine(inference_config, model_config); });

        inference_config.scheduler_config.max_batched_tokens = limit;
        Engine engine(inference_config, model_config);
        const auto rejected = engine.submit(std::vector<std::int32_t>(limit + 1, 1), 1);
        Check(rejected.status == RequestStatus::kError && !rejected.req_id, "Prompt exceeds the effective context");
        const auto accepted = engine.submit(std::vector<std::int32_t>(limit, 1), 1);
        const auto results = engine.step();
        Check(accepted.req_id && results.size() == 1 && results.front().req_id == accepted.req_id &&
                  results.front().status == RequestStatus::kSuccess && !results.front().token_id &&
                  !engine.has_unfinished_requests(),
              "A full-context prefill must fit the exact budget and leave no room for generation");
    }
}

void CheckNamedCheckpoint(const fs::path& directory, const GPT& model, const Tokenizer& tokenizer) {
    model.save(directory);
    Check(!fs::exists(directory / "tokenizer_config.json") && !fs::exists(directory / "tokenizer.json"),
          "Saving a model must not create a tokenizer");
    Check(LoadModel(directory, kLoadDevice)->parameters().size() == model.parameters().size(), "Model depends on tokenizer");
    tokenizer.save(directory);
    model.save(directory);
    // 配置与 checkpoint 不在同一目录，model_dir 应相对配置而非进程工作目录解析。
    const auto config_path = directory.parent_path() / "serve.yaml";
    // 让真实启动路径跑 profile，但将这个小模型的测试池控制在约 64 KiB。
    const double test_ratio = 65536.0 / static_cast<double>(AvailableDeviceMemoryBytes(kLoadDevice));
    std::ofstream(config_path) << "model_spec:\n  base_model:\n    model_dir: " << directory.filename().string()
                               << "\nsetting:\n  device: " << (kLoadDevice == Device::kCUDA ? "cuda" : "cpu")
                               << "\n  scheduler:\n    max_batch_size: 2\n    max_batched_tokens: 6"
                               << "\n    block_manager: {block_size: 4, kv_cache_ratio: " << test_ratio << "}\n";
    CheckOfflineBatch(config_path, tokenizer.vocab_size());
    InferenceConfig tiny_budget;
    tiny_budget.device = kLoadDevice;
    tiny_budget.cache_config.block_size = 4;
    tiny_budget.scheduler_config.max_batch_size = 1;
    tiny_budget.cache_config.kv_cache_ratio = std::numeric_limits<double>::min();
    const auto config_path_json = directory / "config.json";
    const auto config = LoadModelConfig(config_path_json);
    CheckEngineTokenBudget(*config, test_ratio);
    ExpectError("KV cache budget must cover at least one block", [&] { Engine engine(tiny_budget, *config); });

    std::set<fs::path> files;
    for (const auto& entry : fs::directory_iterator(directory)) files.insert(entry.path().filename());
    Check(files == std::set<fs::path>{"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"},
          "Model directory layout");
    Check(config->model_type == GPTConfig::kModelType, "Saved architecture");
    // 配置文件不可替换时，已经替换的权重应恢复为原模型的权重。
    const auto previous_config = directory / "saved-config.json";
    fs::rename(config_path_json, previous_config);
    fs::create_directory(config_path_json);
    GPT replacement(dynamic_cast<const GPTConfig&>(*config), Device::kCPU);
    InitializeGPT(replacement, 42);
    ExpectError("Not a model file: " + config_path_json.string(), [&] { replacement.save(directory); });
    fs::remove(config_path_json);
    fs::rename(previous_config, config_path_json);
    Check(!fs::exists(directory / ".saving"), "Failed export left staging files");

    const auto restored = LoadModel(config_path_json, kLoadDevice);
    const auto restored_tokenizer = LoadTokenizer(directory);
    const auto weights = model.named_parameters();
    const auto loaded = restored->named_parameters();
    Check(restored_tokenizer->encode("dca") == std::vector<std::int32_t>{19}, "Named checkpoint BPE rules");
    Check(weights.size() == loaded.size(), "Named checkpoint parameter count");
    for (std::size_t i = 0; i < weights.size(); ++i) {
        Check(loaded[i].first == weights[i].first, "Named checkpoint parameter name");
        CheckTensor(loaded[i].second.to(Device::kCPU), weights[i].second, "Named checkpoint parameter");
    }

    const auto weight_file = directory / "model.safetensors";
    fs::rename(weight_file, directory / "unused.bin");
    Check(LoadTokenizer(directory)->encode("dca") == tokenizer.encode("dca"), "Tokenizer depends on weights");
    fs::rename(directory / "unused.bin", weight_file);

    const auto fields = nlohmann::json::parse(std::ifstream(config_path_json));
    Check(!fields.contains("parameters"), "Model config must not contain a private weight index");
    auto invalid_fields = fields;
    invalid_fields["heads"] = 1.5;
    const auto invalid_config = directory / "invalid-model.json";
    std::ofstream(invalid_config) << invalid_fields;
    ExpectError("Invalid model dimension: heads", [&] { (void)LoadModelConfig(invalid_config); });

    // 独立读取 safetensors 文件头；修改映射而不移动数据，验证按名称和偏移加载。
    std::ifstream in(weight_file, std::ios::binary);
    std::uint64_t header_size = 0;
    in.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    Check(header_size > 0 && header_size <= fs::file_size(weight_file) - 8, "Invalid safetensors header length");
    std::string header(header_size, 'X');
    in.read(header.data(), header.size());
    const std::string payload{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    in.close();
    auto index = nlohmann::json::parse(header);
    const auto rewrite = [&] {
        auto json = index.dump();
        json.resize((json.size() + 7) / 8 * 8, ' ');
        const std::uint64_t size = json.size();
        std::ofstream out(weight_file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out << json << payload;
    };
    const std::string q = "decoder_0.q.weight", k = "decoder_0.k.weight";
    const auto original = index.at(q);
    const auto existing = restored->parameters();
    const auto embedding_version = existing.front().version();
    for (const auto* key : {"shape", "dtype"}) {
        if (std::string(key) == "shape")
            index[q][key] = {1};
        else
            index[q][key] = "F16";
        rewrite();
        ExpectError("Weight shape or dtype mismatch: " + q, [&] { restored->load_weights(weight_file); });
        Check(existing.front().version() == embedding_version, "Invalid weights modified the existing embedding");
        index[q] = original;
    }
    std::swap(index[q], index[k]);
    rewrite();
    restored->load_weights(weight_file);
    CheckTensor(existing[2].to(Device::kCPU), model.parameters()[3], "Existing Q must follow its weight name");
    CheckTensor(existing[3].to(Device::kCPU), model.parameters()[2], "Existing K must follow its weight name");

    SaveModel(directory, replacement);
    Check(LoadTokenizer(directory)->encode("dca") == tokenizer.encode("dca"), "Saving a model replaced the tokenizer");

    const auto standalone = directory / "standalone";
    tokenizer.save(standalone);
    const auto settings = standalone / "tokenizer_config.json";
    const auto independent = LoadTokenizer(settings);
    const std::string corpus("a\0\xc3\xbf", 4);
    const std::vector<std::int32_t> ids{0, 15, 16, 17};
    Check(independent->encode(corpus) == ids && independent->decode(ids) == corpus, "Standalone tokenizer byte round trip");

    std::ofstream(settings) << R"({"tokenizer_class":"unknown"})";
    ExpectError("Unsupported tokenizer: unknown", [&] { (void)LoadTokenizer(standalone); });
    std::ofstream(settings) << R"({"tokenizer_class":"GPT2TokenizerFast"})";
    const auto tokenizer_file = standalone / "tokenizer.json";
    auto data = nlohmann::json::parse(std::ifstream(tokenizer_file));
    data["model"]["vocab"]["a"] = tokenizer.vocab_size();
    std::ofstream(tokenizer_file) << data;
    ExpectError("Invalid GPT2 token ID", [&] { (void)LoadTokenizer(standalone); });
    fs::remove(tokenizer_file);
    ExpectError("Cannot open GPT2 tokenizer: " + tokenizer_file.string(), [&] { (void)LoadTokenizer(standalone); });
}

void CheckWorkerExecute(Worker& worker, CausalLM& reference, const InferenceConfig& inference_config) {
    const auto& config = reference.config();
    BlockManagerConfig block_manager_config(inference_config, config, 0);
    block_manager_config.budget_bytes = 3 * block_manager_config.block_stride_bytes();
    BlockManager blocks(block_manager_config);
    // 与 Scheduler 一样在 CPU 组批，CUDA 上由 Worker 上传整批 ID。
    const std::int32_t ids[] = {2, 3, 5, 7, 11, 13, 17, 19};
    const Tensor original_ids(ids, {8}, Dtype::kInt32);
    const auto a_ids = original_ids.narrow(0, 0, 3);
    const auto b_ids = original_ids.narrow(0, 3, 5);
    const ModelInputItem a{a_ids.numel(), 0, blocks.block_table(blocks.allocate_block(1).value(), 0), false, 42, false};
    const ModelInputItem b{b_ids.numel(), 0, blocks.block_table(blocks.allocate_block(2).value(), 0), false, 17, true};
    const ModelInput input({a, b}, original_ids);
    const auto original_version = original_ids.version();
    Check(input.input_ids().device() == Device::kCPU, "Worker must receive CPU input IDs");
    const auto batch = worker.execute(input);
    const auto& packed = input.input_ids();
    Check(packed.device() == Device::kCPU && packed.data_ptr() == original_ids.data_ptr() &&
              packed.version() == original_version && packed.nbytes() == sizeof(ids) &&
              std::memcmp(packed.data_ptr(), ids, sizeof(ids)) == 0,
          "Worker must preserve the original CPU input IDs");
    Check(batch.batches.size() == 2 && batch.batches[0].req_id == 42 && batch.batches[1].req_id == 17,
          "Worker must preserve request IDs and input order");
    Check(batch.batches[0].logits.size(0) == config.vocab_size, "Worker uses the checkpoint vocabulary");
    Check(!batch.batches[0].sample_token && batch.batches[1].sample_token.has_value(),
          "only the second request asked for a token");

    const auto check_last_row = [&](const ModelInputItem& item, const Tensor& tokens, const ModelOutputItem& output) {
        const ModelInput request({item}, tokens.to(kLoadDevice));
        Tensor direct({1, config.vocab_size}, Dtype::kFloat32, kLoadDevice);
        const auto projected = reference.forward(request, true, &direct);
        Check(projected.data_ptr() == direct.data_ptr(), "GPT must return the supplied logits buffer");
        const Tensor expected = direct[0].to(Device::kCPU);
        const Tensor single = reference.forward(request, false);
        const Tensor last = single[single.size(0) - 1].to(Dtype::kFloat32).to(Device::kCPU);
        CheckTensor(expected.to(config.dtype).to(Dtype::kFloat32), last,
                    "Rounding the direct GPT projection must recover the original logits");
        if (config.dtype == Dtype::kBFloat16) {
            Check(std::memcmp(expected.data_ptr(), last.data_ptr(), expected.nbytes()) != 0,
                  "FP32 logits must retain more than BF16 precision");
        }
        Check(output.logits.device() == kLoadDevice && output.logits.dtype() == Dtype::kFloat32 &&
                  output.logits.shape() == expected.shape(),
              "Worker must return one vocabulary row on its device");
        const Tensor actual = output.logits.to(Device::kCPU);
        const auto* scores = static_cast<const float*>(expected.data_ptr());
        const auto* values = static_cast<const float*>(actual.data_ptr());
        for (std::size_t i = 0; i < expected.numel(); ++i) {
            Check(std::abs(values[i] - scores[i]) <= 1e-5f + 1e-4f * std::abs(scores[i]),
                  "batched Worker logits differ from the last row of the single-request forward");
        }
        if (item.need_sample()) {
            const auto* best = std::max_element(scores, scores + expected.numel());
            Check(output.sample_token.value() == best - scores, "Worker returned the wrong greedy token");
        }
    };
    check_last_row(a, a_ids, batch.batches[0]);
    check_last_row(b, b_ids, batch.batches[1]);

    const auto version = batch.batches[0].logits.version();
    const auto no_sample = worker.execute(ModelInput({a}, a_ids));
    Check(no_sample.batches.size() == 1 && no_sample.batches[0].req_id == 42 && !no_sample.batches[0].sample_token,
          "a batch without sampling must still return its request");
    Check(no_sample.batches[0].logits.data_ptr() == batch.batches[0].logits.data_ptr(),
          "successive Worker calls must reuse logits slot zero");
    Check(batch.batches[0].logits.version() == version + 1,
          "writing the next batch must invalidate previous logits views exactly once");
    check_last_row(a, a_ids, no_sample.batches[0]);

    // 别名改变了实际存储的元素宽度。Worker 必须在按 Int32 上传前拒绝它。
    auto alias = input.input_ids();
    alias.to_(Dtype::kFloat32).to_(Dtype::kFloat16);
    ExpectError("Model input requires a nonempty Int32 token vector", [&] { worker.execute(input); });
}

bool SupportsProjectionPacking() {
#ifdef MINI_INFER_X86_AVX2
    return cpu::HasAVX2();
#else
    return false;
#endif
}

void CheckWorkerPacking(const fs::path& directory) {
    // 独立词表头也满足打包尺寸，但必须保留二维布局以生成 FP32 logits。
    LlamaConfig model;
    model.dtype = Dtype::kBFloat16;
    model.model_dir = directory;
    model.vocab_size = 32;
    model.channels = 16;
    model.heads = 2;
    model.head_dim = 8;
    model.num_key_value_heads = 1;
    model.intermediate_size = 32;
    model.context_length = 8;
    model.layers = 1;
    model.tie_word_embeddings = false;
    {
        NoGradGuard no_grad;
        Llama llama(model, Device::kCPU);
        for (auto& [name, weight] : llama.named_parameters()) {
            weight.fill_(0.125f);
            if (weight.dim() == 2) {
                weight[1][2].fill_(-0.25f);
                weight[3][5].fill_(0.5f);
            }
            // 仅 gate 含极小值，验证同一组 SwiGLU 的两份权重可用不同布局。
            if (name == "model.layers.0.mlp.gate_proj.weight") weight[0][0].fill_(0x1p-60f);
        }
        llama.save(directory);
    }
    InferenceConfig inference;
    inference.scheduler_config = {1, 8};
    inference.cache_config.block_size = 4;
    {
        const auto plain = LoadCausalLM(model, Device::kCPU);
        const auto references = plain->named_parameters();
        const auto before = GetCPUMemoryStats().allocations;
        const auto packed_model = LoadCausalLM(model, Device::kCPU, LoadConfig{true});
        Check(GetCPUMemoryStats().allocations - before == references.size(),
              "packing must allocate exactly one storage per model parameter");
        // 同设备、同精度的迁移和原目录回存都不能改变运行中的打包权重。
        packed_model->to_(Device::kCPU, Dtype::kBFloat16);
        packed_model->save(directory);
        const auto reloaded = LoadCausalLM(model, Device::kCPU)->named_parameters();
        const auto actual = packed_model->named_parameters();
        Check(actual.size() == references.size() && reloaded.size() == references.size(),
              "packing changed the parameter count");
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto& [name, weight] = actual[i];
            const auto& reference = references[i].second;
            const auto& saved = reloaded[i].second;
            Check(reloaded[i].first == name && saved.shape() == reference.shape() && saved.dtype() == reference.dtype() &&
                      std::memcmp(saved.data_ptr(), reference.data_ptr(), reference.nbytes()) == 0,
                  "saving a packed model must restore checkpoint layout and values");
            Check(name == references[i].first && weight.version() == 1 && weight.nbytes() == reference.nbytes(),
                  "loading must write each parameter exactly once");
            const bool projection = name == "model.layers.0.self_attn.q_proj.weight" ||
                                    name == "model.layers.0.self_attn.o_proj.weight" ||
                                    name == "model.layers.0.mlp.up_proj.weight" ||
                                    name == "model.layers.0.mlp.down_proj.weight";
            Check(reference.dim() <= 2, "packing must be disabled by default");
            if (projection && SupportsProjectionPacking()) {
                Check(weight.dim() == 4 && !weight.requires_grad() && !weight.grad_node(),
                      "packed projection must be an inference-only view");
                const auto restored = weight.transpose(1, 2).contiguous().reshape(reference.shape());
                Check(std::memcmp(restored.data_ptr(), reference.data_ptr(), weight.nbytes()) == 0,
                      "packing changed checkpoint values");
            } else {
                Check(weight.shape() == reference.shape() && weight.requires_grad() &&
                          std::memcmp(weight.data_ptr(), reference.data_ptr(), weight.nbytes()) == 0,
                      "packing changed an ordinary weight");
            }
        }
        NoGradGuard no_grad;
        BlockManagerConfig pool(inference, model, 0);
        pool.budget_bytes = pool.block_stride_bytes();
        BlockManager blocks(pool);
        const auto pages = blocks.block_table(blocks.allocate_block(1).value(), 0);
        const ModelInput input({{1, 0, pages, false}}, full({1}, 1, Dtype::kInt32, Device::kCPU));
        const auto logits = packed_model->forward(input, true).to(Dtype::kFloat32);
        const auto* scores = static_cast<const float*>(logits.data_ptr());
        Check(logits.shape() == std::vector<int>{1, model.vocab_size} &&
                  std::all_of(scores, scores + model.vocab_size, [](float value) { return std::isfinite(value); }),
              "packed Llama forward without Worker buffers");

        packed_model->to_(Dtype::kFloat32);
        const auto converted = packed_model->parameters();
        for (std::size_t i = 0; i < converted.size(); ++i) {
            Check(actual[i].second.shares_storage(converted[i]), "conversion detached a registered parameter handle");
            CheckTensor(converted[i], references[i].second.to(Dtype::kFloat32), "packed Llama conversion to FP32");
        }
        BlockManagerConfig fp32_pool(inference, packed_model->config(), 0);
        fp32_pool.budget_bytes = fp32_pool.block_stride_bytes();
        BlockManager fp32_blocks(fp32_pool);
        const auto fp32_pages = fp32_blocks.block_table(fp32_blocks.allocate_block(1).value(), 0);
        const ModelInput fp32_input({{1, 0, fp32_pages, false}}, input.input_ids());
        plain->to_(Dtype::kFloat32);
        CheckTensor(packed_model->forward(fp32_input, true), plain->forward(fp32_input, true),
                    "Llama forward after unpacking");
    }
    const auto initial = GetCPUMemoryStats().allocated_bytes;
    std::size_t plain_bytes = 0;
    {
        Worker plain(inference, model);
        plain_bytes = GetCPUMemoryStats().allocated_bytes - initial;
    }
    Check(GetCPUMemoryStats().allocated_bytes == initial, "plain Worker retained storage");
    inference.load_config.weight_packing = true;
    Worker packed(inference, model);
    Check(GetCPUMemoryStats().allocated_bytes == initial + plain_bytes, "Worker retained the original weights");
    packed.profile_run();
}

void CheckPackedReload(const GPTConfig& config) {
    NoGradGuard no_grad;
    const auto file = config.model_dir / "model.safetensors";
    GPT model(config, Device::kCPU);
    auto parameters = model.named_parameters();
    auto& [name, q] = parameters.at(2);
    Check(name == "decoder_0.q.weight", "expected the first query projection");
    q.fill_(42);
    const auto old_view = q.transpose(0, 1);
    const auto version = q.version();
    model.load_weights(file, LoadConfig{true});
    const bool packed = SupportsProjectionPacking();
    Check(q.dim() == (packed ? 4 : 2) && q.shares_storage(model.parameters()[2]) && q.version() == version + 1,
          "first load must update existing parameter handles");
    if (packed) {
        Check(!q.shares_storage(old_view) && static_cast<const BFloat16*>(old_view.data_ptr())[0].bits == EncodeBFloat16(42),
              "a view of the old matrix must not see packed bytes");
    }

    // 文件里多一层，已登记的权重都能匹配，最后才会发现数量不对。
    auto extra_config = config;
    ++extra_config.layers;
    GPT extra(extra_config, Device::kCPU);
    InitializeGPT(extra, 13);
    const auto extra_dir = config.model_dir / "extra-layer";
    extra.save(extra_dir);
    const auto before = q.clone();
    ExpectError("Weight count differs from model", [&] { model.load_weights(extra_dir / "model.safetensors"); });
    Check(q.version() == version + 1 && q.shape() == before.shape() &&
              std::memcmp(q.data_ptr(), before.data_ptr(), q.nbytes()) == 0,
          "invalid checkpoint changed the existing layout or values");

    q.zero_();
    model.load_weights(file, LoadConfig{true});
    Check(q.shape() == before.shape() && std::memcmp(q.data_ptr(), before.data_ptr(), q.nbytes()) == 0,
          "repacking an existing model did not reload the checkpoint");
    model.load_weights(file);
    const auto reference = LoadCausalLM(config, Device::kCPU)->parameters();
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto& weight = parameters[i].second;
        Check(weight.shape() == reference[i].shape() && weight.requires_grad() == reference[i].requires_grad() &&
                  std::memcmp(weight.data_ptr(), reference[i].data_ptr(), weight.nbytes()) == 0,
              "default reload must restore ordinary checkpoint parameters");
    }

    // 同一层原本可以打包，新文件中的极小值使这一层回退到二维布局。
    q[0][0].fill_(0x1p-60f);
    const auto fallback_dir = config.model_dir / "tiny";
    model.save(fallback_dir);
    model.load_weights(file, LoadConfig{true});
    model.load_weights(fallback_dir / "model.safetensors", LoadConfig{true});
    Check(q.dim() == 2 && static_cast<const BFloat16*>(q.data_ptr())[0].bits == EncodeBFloat16(0x1p-60f),
          "repacking fallback must use the new matrix and its logical shape");
}

void CheckGPTPacking(const fs::path& directory) {
    GPTConfig config{32, 8, 16, 2, 1};
    config.dtype = Dtype::kBFloat16;
    config.model_dir = directory;
    {
        GPT model(config, Device::kCPU);
        InitializeGPT(model, 7);
        model.save(directory);
    }
    if (kLoadDevice == Device::kCPU) CheckPackedReload(config);
    InferenceConfig inference;
    inference.load_config.weight_packing = true;
    inference.scheduler_config = {1, 8};
    inference.cache_config.block_size = 4;
    {
        const auto loaded = LoadCausalLM(config, inference.device, inference.load_config);
        for (const auto& [name, weight] : loaded->named_parameters()) {
            if (name == "token_embedding.weight") {
                Check(weight.dim() == 2, "GPT tied embedding must remain a matrix");
            } else if (weight.dim() != 1) {
                Check(weight.dim() == (SupportsProjectionPacking() ? 4 : 2), "unexpected GPT projection layout");
            }
        }
        if (kLoadDevice == Device::kCUDA) {
            loaded->to_(Device::kCUDA);
            const auto converted = loaded->parameters();
            const auto reference = LoadCausalLM(config, Device::kCPU)->parameters();
            for (std::size_t i = 0; i < converted.size(); ++i) {
                Check(converted[i].device() == Device::kCUDA && converted[i].shape() == reference[i].shape(),
                      "packed GPT migration must restore the original shape on CUDA");
                const auto host = converted[i].to(Device::kCPU);
                Check(std::memcmp(host.data_ptr(), reference[i].data_ptr(), host.nbytes()) == 0,
                      "packed GPT migration changed the values");
            }
            return;
        }
    }
    Worker worker(inference, config);
    worker.profile_run();
}

void CheckLastLogitsBudget(const fs::path& path, Dtype dtype) {
    // 32 个 token 可由 16 条请求共享。用大词表使投影占用明显超过其余临时空间。
    GPTConfig config{8192, 32, 8, 2, 1};
    config.dtype = dtype;
    {
        GPT model(config, Device::kCPU);
        InitializeGPT(model, 1337);
        model.save(path);
    }
    InferenceConfig inference;
    inference.device = kLoadDevice;
    inference.scheduler_config = {16, 32, 0};
    inference.cache_config.block_size = 4;
    const auto loaded = LoadModelConfig(path / "config.json");
    Worker worker(inference, *loaded);
    const auto peak = worker.profile_run();
    // FP32 缓冲区在试跑前已分配，试跑时不应再分配任何精度的整批 logits。
    const auto row_bytes = config.vocab_size * dtype_size(dtype);
    Check(peak > 0 && peak < 16 * row_bytes, "Worker must project directly into the preallocated buffer");
    if (dtype == Dtype::kBFloat16) {
        NoGradGuard no_grad;
        CheckWorkerExecute(worker, *LoadCausalLM(*loaded, kLoadDevice), inference);
    }
}

void TestModelRoundTrip(const fs::path& path) {
    // ByteLevel 用 Ċ、Ā、Ã、¿ 分别表示换行、NUL 和 ÿ 的两个 UTF-8 字节。
    const auto tokenizer = MakeGPT2Tokenizer(
        {{"a", 0}, {"b", 1}, {"c", 2}, {"d", 3}, {"e", 4}, {"f", 5}, {"g", 6}, {"h", 7}, {"i", 8}, {"j", 9}, {"k", 10}, {"l", 11}, {"m", 12}, {"n", 13}, {"Ċ", 14}, {"Ā", 15}, {"Ã", 16}, {"¿", 17}, {"ca", 18}, {"dca", 19}},
        {"c a", "d ca"});
    const GPTConfig config{tokenizer.vocab_size(), 6, 8, 2, 2};
    constexpr std::uint32_t seed = 7;
    GPT model(config, Device::kCPU);
    InitializeGPT(model, seed);
    NogradNode no_grad;
    CheckInitialParameters(model, seed);

    Tensor final_scale = model.parameters().back();
    final_scale.fill_(0.5f);
    model.save(path);
    tokenizer.save(path);
    InferenceConfig inference_config;
    inference_config.scheduler_config.max_batch_size = 2;
    inference_config.device = kLoadDevice;
    inference_config.max_seq_len = config.context_length + 1;
    inference_config.cache_config.block_size = 4;
    const auto model_config = LoadModelConfig(path / "config.json");
    Worker worker(inference_config, *model_config);
    // 块池尚未建立，试跑两条达到模型上下文上限的序列。
    const auto peak = worker.profile_run();
    Check(peak >= 2u * config.context_length * config.channels * sizeof(float),
          "Worker prefill profile must include the full input activations");
    auto restored = LoadModel(path, kLoadDevice);
    auto restored_tokenizer = LoadTokenizer(path);
    CheckWorkerExecute(worker, dynamic_cast<CausalLM&>(*restored), inference_config);
    CheckModuleTraversal(*restored);
    const auto& loaded = restored->config();
    Check(loaded.vocab_size == config.vocab_size &&
              loaded.context_length == config.context_length &&
              loaded.channels == config.channels && loaded.heads == config.heads &&
              loaded.layers == config.layers,
          "Checkpoint model configuration");
    Check(restored_tokenizer->encode("dca") == tokenizer.encode("dca"), "Checkpoint vocabulary");

    const auto weights = model.parameters();
    const auto loaded_weights = restored->parameters();
    Check(loaded_weights.size() == weights.size(), "Checkpoint parameter count");
    for (std::size_t i = 0; i < weights.size(); ++i) {
        Check(loaded_weights[i].device() == kLoadDevice, "Checkpoint parameter is on the wrong device");
        CheckTensor(loaded_weights[i].to(Device::kCPU), weights[i], "Checkpoint parameter data or metadata");
    }

    const std::string text = "\ndca";
    const auto ids = tokenizer.encode(text);
    Check(restored_tokenizer->encode(text) == ids && restored_tokenizer->decode(ids) == text,
          "Checkpoint token IDs");
    const Tensor prompt(ids.data(), {static_cast<int>(ids.size())}, Dtype::kInt32);
    const auto prefill = [&](CausalLM& lm, Device device) {
        auto prefill_config = inference_config;
        prefill_config.device = device;
        const auto block_size = prefill_config.cache_config.block_size;
        const auto page_count = (prompt.numel() - 1) / block_size + 1;
        BlockManagerConfig block_manager_config(prefill_config, lm.config(), 0);
        block_manager_config.budget_bytes = page_count * block_manager_config.block_stride_bytes();
        BlockManager blocks(block_manager_config);
        const auto pages = blocks.allocate_block(page_count);
        Check(pages.has_value(), "allocate checkpoint prefill pages");
        return lm.forward(ModelInput({{prompt.numel(), 0, blocks.block_table(*pages, 0), false}}, prompt.to(device)), false);
    };
    const Tensor logits = prefill(dynamic_cast<CausalLM&>(*restored), kLoadDevice);
    const Tensor reference = prefill(model, Device::kCPU);
    Check(logits.device() == kLoadDevice, "Checkpoint logits are on the wrong device");
    if (kLoadDevice == Device::kCPU) {
        CheckTensor(logits, reference, "Checkpoint logits");
    } else {
        const Tensor host = logits.to(Device::kCPU);
        Check(host.shape() == reference.shape() && host.dtype() == Dtype::kFloat32, "CUDA logits metadata");
        const auto* actual = static_cast<const float*>(host.data_ptr());
        const auto* expected = static_cast<const float*>(reference.data_ptr());
        for (std::size_t i = 0; i < reference.numel(); ++i) {
            Check(std::abs(actual[i] - expected[i]) <= 1e-5f + 1e-4f * std::abs(expected[i]),
                  "CUDA checkpoint logits differ from CPU");
        }
    }

    CheckNamedCheckpoint(path.parent_path() / "named", model, tokenizer);

    const auto weight_file = path / "model.safetensors";
    fs::resize_file(weight_file, fs::file_size(weight_file) - 1);
    ExpectError("Invalid weight offsets: " + model.named_parameters().back().first,
                [&] { (void)LoadModel(path, kLoadDevice); });

    const auto& owned_config = model.config();
    model.to_(Dtype::kBFloat16);
    Check(&owned_config != &config && owned_config.dtype == Dtype::kBFloat16 && config.dtype == Dtype::kFloat32,
          "Converting GPT must leave the caller's config unchanged");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;

    fs::path directory;
    bool owns_directory = false;
    int result = 0;
    try {
#ifdef GPT_CHECKPOINT_TEST_CUDA
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const char* prefix = kLoadDevice == Device::kCUDA ? "mini-infer-gpt-cuda-" : "mini-infer-gpt-cpu-";
        directory = fs::temp_directory_path() / (prefix + std::to_string(stamp));
        owns_directory = fs::create_directory(directory);
        Check(owns_directory, "Checkpoint test directory already exists");
        CheckConfigDispatch(directory / "config.json");
        CheckLlama(directory / "llama-tied", true);
        CheckLlama(directory / "llama-untied", false);
        CheckLlama(directory / "llama-bf16", true, Dtype::kBFloat16);
        if (kLoadDevice == Device::kCPU) CheckWorkerPacking(directory / "worker-packing");
        CheckGPTPacking(directory / "gpt-packing");
        CheckLastLogitsBudget(directory / "last-logits", Dtype::kFloat32);
        CheckLastLogitsBudget(directory / "last-logits-bf16", Dtype::kBFloat16);
        TestModelRoundTrip(directory / "exported");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }

    if (owns_directory) {
        std::error_code error;
        fs::remove_all(directory, error);
    }
    return result;
}
