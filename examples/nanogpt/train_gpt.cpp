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
#include <vector>

#include "gpt_cli.h"
#include "gpt_generate.h"
#include "mini_infer/autograd.h"
#include "mini_infer/io/checkpoint.h"
#include "mini_infer/models/gpt.h"
#include "mini_infer/ops/loss_fn.h"
#include "mini_infer/optim/adam.h"
#include "mini_infer/runtime/synchronize.h"
#include "mini_infer/tokenizer/bpe_tokenizer.h"

namespace {
using namespace mtensor;
using TokenIds = std::vector<std::int32_t>;

int ReadPositiveInt(const nlohmann::json& node, const char* key) {
    const auto& value = node.at(key);
    if (!value.is_number_integer() || value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(key) + " must be a positive integer");
    }
    return value.get<int>();
}

Tensor WindowLoss(GPT& model, const TokenIds& tokens, std::size_t start, int length, Device device) {
    const Tensor input(tokens.data() + start, {length}, Dtype::kInt32, device);
    const Tensor target(tokens.data() + start + 1, {length}, Dtype::kInt32, device);
    return cross_entropy(model(input), target);
}

float ReadLoss(const Tensor& loss) {
    NogradNode no_grad;
    const Tensor host = loss.to(Device::kCPU);
    return *static_cast<const float*>(host.data_ptr());
}

double Evaluate(GPT& model, const TokenIds& tokens, std::size_t begin, std::size_t end,
                int length, Device device) {
    NogradNode no_grad;
    // 每次评估使用相同的窗口。
    std::mt19937 rng(42);
    std::uniform_int_distribution<std::size_t> window(begin, end - length - 1);
    constexpr int samples = 16;
    double total = 0.0;
    for (int i = 0; i < samples; ++i) {
        total += ReadLoss(WindowLoss(model, tokens, window(rng), length, device));
    }
    return total / samples;
}

void EvaluateAndLog(std::ostream& training_log, GPT& model, const TokenIds& tokens, std::size_t train_end,
                    int context_length, Device device, int step) {
    const double train_loss = Evaluate(model, tokens, 0, train_end, context_length, device);
    const double val_loss = Evaluate(model, tokens, train_end, tokens.size(), context_length, device);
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
        const auto root = ReadConfig(config_path);
        const auto& architecture = root.at("model");
        const auto model_dir = ReadPath(architecture, "model_dir", config_path);
        const Device device = ReadDevice(architecture);
        const char* backend = device == Device::kCUDA ? "cuda" : "cpu";
        const auto& training = root.at("training");
        const int batch_size = ReadPositiveInt(training, "batch_size");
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
        const int target_vocab_size = ReadPositiveInt(root.at("tokenizer"), "target_vocab_size");
        const std::string_view text(corpus);
        const auto split = text.size() * 9 / 10;
        const auto train_text = text.substr(0, split);
        std::cout << "Training BPE tokenizer (target vocab=" << target_vocab_size << ")..." << std::endl;
        const BPETokenizer tokenizer(train_text, target_vocab_size);
        TokenIds tokens = tokenizer.encode(train_text);
        const std::size_t train_end = tokens.size();
        const TokenIds validation = tokenizer.encode(text.substr(split));
        tokens.insert(tokens.end(), validation.begin(), validation.end());
        const GPTConfig config{tokenizer.vocab_size(), ReadPositiveInt(architecture, "context_length"),
                               ReadPositiveInt(architecture, "channels"), ReadPositiveInt(architecture, "heads"),
                               ReadPositiveInt(architecture, "layers")};
        const auto context = static_cast<std::size_t>(config.context_length);
        if (train_end <= context || tokens.size() - train_end <= context) {
            throw std::invalid_argument("Training and validation splits both need more tokens than the context length");
        }

        GPT model(config, device);
        Adam optimizer(model.parameters(), training.at("learning_rate").get<float>(),
                       training.at("beta1").get<float>(), training.at("beta2").get<float>());
        const Tensor loss_scale = full({}, 1.0f / batch_size, Dtype::kFloat32, device);
        std::filesystem::create_directories(log_path.parent_path());
        std::ofstream training_log;
        training_log.exceptions(std::ios::failbit | std::ios::badbit);
        training_log.open(log_path, std::ios::app);
        std::size_t parameters = 0;
        for (const Tensor& parameter : model.parameters()) parameters += parameter.numel();
        std::ostringstream start;
        start << "device=" << backend << " parameters=" << parameters << " vocab=" << config.vocab_size
              << " context=" << config.context_length << " layers=" << config.layers
              << " heads=" << config.heads << " channels=" << config.channels << " batch_size=" << batch_size
              << " train_tokens=" << train_end << " val_tokens=" << tokens.size() - train_end;
        training_log << "[INFO] " << start.str() << std::endl;
        std::cout << start.str() << '\n';
        EvaluateAndLog(training_log, model, tokens, train_end, config.context_length, device, 0);

        std::mt19937 rng(1337);
        std::uniform_int_distribution<std::size_t> window(0, train_end - context - 1);
        for (int iteration = 0; iteration < steps; ++iteration) {
            const int step = iteration + 1;
            const auto begin = std::chrono::steady_clock::now();
            optimizer.zero_grad();
            double loss_sum = 0.0;
            for (int sequence = 0; sequence < batch_size; ++sequence) {
                Tensor loss = WindowLoss(model, tokens, window(rng), config.context_length, device);
                const float value = ReadLoss(loss);
                if (!std::isfinite(value)) throw std::runtime_error("Training loss is not finite");
                loss.backward(loss_scale);
                loss_sum += value;
            }
            optimizer.step();
            Synchronize(device);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            std::ostringstream stats;
            stats << "step=" << step << '/' << steps << " loss=" << loss_sum / batch_size
                  << " elapsed_ms=" << elapsed_ms;
            training_log << "[INFO] " << stats.str() << std::endl;
            if (step == 1 || step % 20 == 0 || step == steps) std::cout << stats.str() << '\n';
            if (step == steps || step % 200 == 0) {
                EvaluateAndLog(training_log, model, tokens, train_end, config.context_length, device, step);
            }
        }
        SaveCheckpoint(model_dir, model, tokenizer);
        const std::string saved = "saved checkpoint " + model_dir.string();
        training_log << "[INFO] " << saved << std::endl;
        std::cout << saved << '\n';
        const std::string prompt = corpus.substr(0, 10);
        std::mt19937 sample_rng(1338);
        const std::string generated = GenerateGPT(model, tokenizer, prompt, device, sample_rng);
        const std::string sample = "[test input]: " + prompt + "\n[test output]: " + generated;
        training_log << "[INFO] " << sample << std::endl;
        std::cout << sample << '\n';
    } catch (const std::exception& error) {
        std::cerr << "GPT training failed: " << error.what() << '\n';
        return 1;
    }
}
