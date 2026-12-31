#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "bench_common.h"
#include "core/profiler/profiler.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor::bench {
namespace fs = std::filesystem;

Config LoadConfig(int argc, char** argv, const std::string& suite) {
    fs::path path;
    std::string output;
    Config config;
    config.profiling = profile::Initialize();
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i + 1];
        if (key == "--config")
            path = fs::u8path(value);
        else if (key == "--output")
            output = value;
        else if (key == "--mode" && suite == "throughput" && (value == "fixed" || value == "continuous")) {
            config.mode = value;
        } else {
            throw std::invalid_argument("Invalid argument: " + key + " " + value);
        }
    }
    if (path.empty()) throw std::invalid_argument("Expected --config <main.yaml>");
    const auto root = ReadYamlConfig(path);
    const auto bench_path = ReadPath(root, "benchmark", path);
    const auto bench = ReadYamlConfig(bench_path);
    config.workload = GetNode(bench, suite.c_str());
    if (!config.workload.IsMap()) throw std::invalid_argument(suite + " must be a mapping");
    if (bench["seed"]) config.seed = bench["seed"].as<std::uint32_t>();
    if (bench["warmup"]) config.warmup = bench["warmup"].as<int>();
    if (bench["repeat"]) config.repeat = bench["repeat"].as<int>();
    if (config.warmup < 0 || config.repeat < 1) {
        throw std::invalid_argument("Expected warmup >= 0 and repeat >= 1");
    }
    if (const auto settings = bench["output"]) {
        if (!settings.IsMap()) throw std::invalid_argument("output must be a mapping");
        if (settings["format"]) config.format = settings["format"].as<std::string>();
        if (settings["output_dir"]) config.output_dir = ReadPath(settings, "output_dir", bench_path);
    }
    if (!output.empty()) config.format = output;
    if (config.format != "md" && config.format != "json" && config.format != "jsonl") {
        throw std::invalid_argument("Expected output format md, json or jsonl");
    }
    config.inference_config = LoadInferenceConfig(GetNode(root, "setting"));
    config.model_config = LoadModelConfig(GetNode(root, "model_spec"), path);
    return config;
}

std::size_t Length(const YAML::Node& node, bool allow_zero) {
    const int value = node.as<int>();
    if (value < 0 || (!allow_zero && value == 0)) {
        throw std::invalid_argument("Invalid length or count: " + node.Scalar());
    }
    return static_cast<std::size_t>(value);
}

std::vector<std::size_t> Lengths(const YAML::Node& node, bool allow_zero) {
    if (!node.IsSequence() || node.size() == 0) throw std::invalid_argument("Expected a nonempty list of lengths");
    std::vector<std::size_t> lengths;
    for (const auto& value : node) lengths.push_back(Length(value, allow_zero));
    return lengths;
}

Json Metadata(const Config& config) {
    const auto& model_config = *config.model_config;
    const auto path = model_config.model_dir / "model.safetensors";
    // 加载器已验证权重同类型且数据连续；去掉文件头后只剩参数字节。
    std::ifstream file(path, std::ios::binary);
    std::uint64_t header = 0;
    const auto bytes = fs::file_size(path);
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || header > bytes - sizeof(header)) {
        throw std::runtime_error("Invalid safetensors header: " + path.u8string());
    }
    const auto size = bytes - sizeof(header) - header;
    const bool cuda = config.inference_config.device == Device::kCUDA;
    const auto now = std::time(nullptr);
    char timestamp[32]{};
    std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    const auto kv_dtype = config.inference_config.cache_config.resolve_kv_cache_dtype(model_config.dtype);
    // 与 llama.cpp 的 type_k 和 type_v 使用相同的精度名。
    const char* kv_type = "f32";
    if (kv_dtype == Dtype::kBFloat16) kv_type = "bf16";
    if (kv_dtype == Dtype::kFloat16) kv_type = "f16";
    Json row = {
        {"build_commit", BENCH_MINI_REVISION},
        {"backends", cuda ? "CUDA" : "CPU"},
        {"test_time", timestamp},
        {"model_filename", path.u8string()},
        {"model_type", model_config.model_dir.filename().u8string()},
        {"model_size", size},
        {"model_n_params", size / dtype_size(model_config.dtype)},
        {"dtype", dtype_name(model_config.dtype)},
        {"weight_packing", config.inference_config.load_config.weight_packing},
        {"type_k", kv_type},
        {"type_v", kv_type},
        {"n_batch", config.inference_config.scheduler_config.max_batched_tokens},
        {"max_batch_size", config.inference_config.scheduler_config.max_batch_size},
        {"block_size", config.inference_config.cache_config.block_size},
        {"kv_cache_ratio", config.inference_config.cache_config.kv_cache_ratio},
        {"max_seq_len", std::min<std::size_t>(model_config.context_length, config.inference_config.max_seq_len)},
        {"seed", config.seed},
        {"warmup", config.warmup},
        {"repeat", config.repeat},
    };
#ifdef ENABLE_CUDA
    if (cuda) {
        int index;
        cudaDeviceProp props{};
        if (cudaGetDevice(&index) != cudaSuccess || cudaGetDeviceProperties(&props, index) != cudaSuccess) {
            throw std::runtime_error("Cannot query CUDA device");
        }
        row["gpu_info"] = props.name;
    }
#endif
    return row;
}

double Mean(const std::vector<double>& samples) {
    return std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
}

static double StdDev(const std::vector<double>& samples, double mean) {
    double sum = 0;
    for (double value : samples) sum += (value - mean) * (value - mean);
    return samples.size() > 1 ? std::sqrt(sum / (samples.size() - 1)) : 0;
}

void AddStats(Json& row, const std::vector<std::int64_t>& times, const std::vector<double>& rates) {
    std::vector<double> ns;
    ns.reserve(times.size());
    for (auto t : times) ns.push_back(static_cast<double>(t));
    const auto avg_ns = Mean(ns);
    const auto avg_ts = Mean(rates);
    row["samples_ns"] = times;
    row["samples_ts"] = rates;
    row["avg_ns"] = static_cast<std::int64_t>(avg_ns);
    row["stddev_ns"] = static_cast<std::int64_t>(StdDev(ns, avg_ns));
    row["avg_ts"] = avg_ts;
    row["stddev_ts"] = StdDev(rates, avg_ts);
}

void WriteReport(const Config& config, const std::string& suite, const std::string& table, const Json& rows) {
    if (rows.empty()) throw std::runtime_error("No runnable cases for " + suite);
    std::string report;
    if (config.format == "md") {
        report = table;
        if (rows.front().contains("model_load_ms")) {
            report += "\n" + suite + (suite == "throughput" ? " (fixed)" : "") +
                      " model load | " + rows.front().at("model_load_ms").dump() + " ms\n";
        }
    } else if (config.format == "json")
        report = rows.dump(2) + "\n";
    else {
        for (const auto& row : rows) report += row.dump() + "\n";
    }
    if (!config.output_dir.empty()) {
        fs::create_directories(config.output_dir);
        const auto path = config.output_dir / (suite + "." + config.format);
        std::ofstream file(path, std::ios::binary);
        file << report;
        file.close();
        if (!file) throw std::runtime_error("Cannot write " + path.u8string());
    }
    std::cout << report;
}

} // namespace mtensor::bench
