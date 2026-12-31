#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/model_config/model_config.h"

namespace mtensor::bench {

using Json = nlohmann::json;

struct Config {
    bool profiling = false;
    InferenceConfig inference_config;
    std::unique_ptr<ModelConfig> model_config;
    int warmup = 1;
    int repeat = 5;
    std::uint32_t seed = 42;
    std::string format = "md";
    std::filesystem::path output_dir;
    std::string mode;
    YAML::Node workload;
};

struct ModelCase {
    std::size_t prefill, decode, depth, batch_size;
};

struct ModelSample {
    std::int64_t prefill_ns, decode_ns;
};

struct ModelResult {
    ModelCase test;
    std::vector<ModelSample> samples;
    double model_load_ms = 0;
};

struct ContinuousCase {
    bool random;
    std::size_t num_requests;
    std::size_t min_input, max_input;
    std::size_t min_output, max_output;
    bool ignore_eos;
};

struct ContinuousSample {
    std::int64_t elapsed_ns;
    std::size_t input_tokens, output_tokens;
};

struct ContinuousResult {
    ContinuousCase test;
    std::vector<ContinuousSample> samples;
};

std::vector<ModelResult> RunModelBench(const Config& config, const std::vector<ModelCase>& cases, bool fixed);
std::vector<ContinuousResult> RunContinuous(const Config& config, const std::vector<ContinuousCase>& cases);

Config LoadConfig(int argc, char** argv, const std::string& suite);
std::size_t Length(const YAML::Node& node, bool allow_zero = false);
std::vector<std::size_t> Lengths(const YAML::Node& node, bool allow_zero = false);
Json Metadata(const Config& config);
double Mean(const std::vector<double>& samples);
void AddStats(Json& row, const std::vector<std::int64_t>& times, const std::vector<double>& rates);
void WriteReport(const Config& config, const std::string& suite, const std::string& table, const Json& rows);

} // namespace mtensor::bench
