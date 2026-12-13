#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpt_cli.h"
#include "gpt_generate.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/ops/loss_fn.h"
#include "mini_infer/optim/adam.h"
#include "mini_infer/core/runtime/synchronize.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"

namespace {
using namespace mtensor;
using TokenIds = std::vector<std::int32_t>;

int ReadPositiveInt(const YAML::Node& node, const char* key) {
    const int value = GetNode(node, key).as<int>();
    if (value <= 0) throw std::invalid_argument(std::string(key) + " must be a positive integer");
    return value;
}

Tensor BatchLoss(GPT& model, const TokenIds& tokens, const std::vector<std::size_t>& starts,
                 int length, const InferenceConfig& inference_config) {
    if (starts.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / length)) {
        throw std::invalid_argument("Training batch is too large");
    }
    const Device device = inference_config.device;
    const auto blocks_per_sequence = (length - 1) / inference_config.cache_config.block_size + 1;
    const auto model_config = GetCommonModelConfig(model.config());
    BlockManager blocks(MakeGPTBlockManagerConfig(inference_config, model_config, blocks_per_sequence * starts.size()));
    std::vector<ModelInputItem> batches;
    TokenIds targets;
    batches.reserve(starts.size());
    targets.reserve(starts.size() * length);
    for (const auto start : starts) {
        Tensor ids(tokens.data() + start, {length}, Dtype::kInt32, device);
        const auto pages = blocks.allocate_block(blocks_per_sequence).value();
        batches.emplace_back(std::move(ids), 0, blocks.block_addresses(pages, 0), false);
        targets.insert(targets.end(), tokens.begin() + start + 1, tokens.begin() + start + length + 1);
    }
    const Tensor target(targets.data(), {static_cast<int>(targets.size())}, Dtype::kInt32, device);
    return cross_entropy(model.forward(ModelInput(std::move(batches))), target);
}

float ReadLoss(const Tensor& loss) {
    NogradNode no_grad;
    const Tensor host = loss.to(Device::kCPU);
    return *static_cast<const float*>(host.data_ptr());
}

double Evaluate(GPT& model, const TokenIds& tokens, std::size_t begin, std::size_t end,
                int length, const InferenceConfig& inference_config) {
    NogradNode no_grad;
    // 每次评估使用相同的窗口。
    std::mt19937 rng(42);
    std::uniform_int_distribution<std::size_t> window(begin, end - length - 1);
    constexpr int samples = 16;
    std::vector<std::size_t> starts;
    starts.reserve(samples);
    for (int i = 0; i < samples; ++i) {
        starts.push_back(window(rng));
    }
    return ReadLoss(BatchLoss(model, tokens, starts, length, inference_config));
}

void EvaluateAndLog(std::ostream& training_log, GPT& model, const TokenIds& tokens, std::size_t train_end,
                    int context_length, const InferenceConfig& inference_config, int step) {
    const double train_loss = Evaluate(model, tokens, 0, train_end, context_length, inference_config);
    const double val_loss = Evaluate(model, tokens, train_end, tokens.size(), context_length, inference_config);
    if (!std::isfinite(train_loss) || !std::isfinite(val_loss)) {
        throw std::runtime_error("Evaluation loss is not finite");
    }
    std::ostringstream summary;
    summary << "eval step=" << step << " train_loss=" << train_loss << " val_loss=" << val_loss;
    training_log << "[INFO] " << summary.str() << std::endl;
    std::cout << summary.str() << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    using namespace mtensor;
    try {
        const auto config_path = ConfigPath(argc, argv);
        const auto root = ReadYamlConfig(config_path);
        const auto architecture = GetNode(GetNode(root, "model_spec"), "base_model");
        const auto model_dir = ReadPath(architecture, "model_dir", config_path);
        const auto inference = LoadInferenceConfig(GetNode(root, "setting"));
        const Device device = inference.device;
        const char* backend = device == Device::kCUDA ? "cuda" : "cpu";
        const auto training = GetNode(root, "training");
        const auto max_batch_size = inference.scheduler_config.max_batch_size;
        const int steps = ReadPositiveInt(training, "steps");
        const auto corpus_path = ReadPath(training, "corpus", config_path);
        const auto log_path = ReadPath(training, "log", config_path);
        if (std::filesystem::exists(model_dir) && !std::filesystem::is_directory(model_dir)) {
            throw std::invalid_argument("Training model_dir must be a directory: " + model_dir.string());
        }
        if (!std::filesystem::is_regular_file(corpus_path)) {
            throw std::invalid_argument("Corpus not found: " + corpus_path.string());
        }

        std::ifstream file(corpus_path, std::ios::binary);
        if (!file) throw std::runtime_error("Could not open corpus: " + corpus_path.string());
        const std::string corpus((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const auto tokenizer_config = root["tokenizer"];
        const int target_vocab_size = tokenizer_config ? ReadPositiveInt(tokenizer_config, "target_vocab_size") : ReadPositiveInt(architecture, "vocab_size");
        const std::string_view text(corpus);
        const auto split = text.size() * 9 / 10;
        const auto train_text = text.substr(0, split);
        std::cout << "Training BPE tokenizer (target vocab=" << target_vocab_size << ")..." << std::endl;
        const BPETokenizer tokenizer(train_text, target_vocab_size);
        TokenIds tokens = tokenizer.encode(train_text);
        const std::size_t train_end = tokens.size();
        const TokenIds validation = tokenizer.encode(text.substr(split));
        tokens.insert(tokens.end(), validation.begin(), validation.end());
        GPTConfig config{tokenizer.vocab_size(), ReadPositiveInt(architecture, "context_length"),
                         ReadPositiveInt(architecture, "channels"), ReadPositiveInt(architecture, "heads"),
                         ReadPositiveInt(architecture, "layers")};
        config.model_dir = model_dir;
        const auto context = static_cast<std::size_t>(config.context_length);
        if (train_end <= context || tokens.size() - train_end <= context) {
            throw std::invalid_argument("Training and validation splits both need more tokens than the context length");
        }

        GPT model(config, device);
        Adam optimizer(model.parameters(), GetNode(training, "learning_rate").as<float>(),
                       GetNode(training, "beta1").as<float>(), GetNode(training, "beta2").as<float>());
        std::filesystem::create_directories(log_path.parent_path());
        std::ofstream training_log;
        training_log.exceptions(std::ios::failbit | std::ios::badbit);
        training_log.open(log_path, std::ios::app);
        std::size_t parameters = 0;
        for (const Tensor& parameter : model.parameters()) parameters += parameter.numel();
        std::ostringstream start;
        start << "device=" << backend << " parameters=" << parameters << " vocab=" << config.vocab_size
              << " context=" << config.context_length << " layers=" << config.layers
              << " heads=" << config.heads << " channels=" << config.channels << " max_batch_size=" << max_batch_size
              << " train_tokens=" << train_end << " val_tokens=" << tokens.size() - train_end;
        training_log << "[INFO] " << start.str() << std::endl;
        std::cout << start.str() << '\n';
        EvaluateAndLog(training_log, model, tokens, train_end, config.context_length, inference, 0);

        std::mt19937 rng(1337);
        std::uniform_int_distribution<std::size_t> window(0, train_end - context - 1);
        std::vector<std::size_t> starts(max_batch_size);
        for (int iteration = 0; iteration < steps; ++iteration) {
            const int step = iteration + 1;
            const auto begin = std::chrono::steady_clock::now();
            optimizer.zero_grad();
            for (auto& start : starts) start = window(rng);
            Tensor loss = BatchLoss(model, tokens, starts, config.context_length, inference);
            const float value = ReadLoss(loss);
            if (!std::isfinite(value)) throw std::runtime_error("Training loss is not finite");
            loss.backward();
            optimizer.step();
            Synchronize(device);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            std::ostringstream stats;
            stats << "step=" << step << '/' << steps << " loss=" << value
                  << " elapsed_ms=" << elapsed_ms;
            training_log << "[INFO] " << stats.str() << std::endl;
            if (step == 1 || step % 20 == 0 || step == steps) std::cout << stats.str() << '\n';
            if (step == steps || step % 200 == 0) {
                EvaluateAndLog(training_log, model, tokens, train_end, config.context_length, inference, step);
            }
        }
        model.save(model_dir);
        tokenizer.save(model_dir);
        const std::string saved = "saved model " + model_dir.string();
        training_log << "[INFO] " << saved << std::endl;
        std::cout << saved << '\n';
        const std::string prompt = corpus.substr(0, 10);
        std::mt19937 sample_rng(1338);
        const auto sampling_config = SamplingConfig::load_from_model(config);
        const auto generated = GenerateGPT(model, tokenizer, prompt, inference, sampling_config, sample_rng);
        if (!generated) return 1;
        const std::string sample = "[test input]: " + prompt + "\n[test output]: " + *generated;
        training_log << "[INFO] " << sample << std::endl;
        std::cout << sample << '\n';
    } catch (const std::exception& error) {
        std::cerr << "GPT training failed: " << error.what() << '\n';
        return 1;
    }
}
