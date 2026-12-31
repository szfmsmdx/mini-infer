#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "bench_common.h"

namespace mtensor::bench {
namespace {

std::vector<ModelCase> LatencyCases(const YAML::Node& spec) {
    std::vector<ModelCase> cases;
    const auto depths = spec["context_depth"] ? Lengths(spec["context_depth"], true)
                                              : std::vector<std::size_t>{0};
    for (auto depth : depths) {
        if (const auto prefill = spec["prefill"]) {
            for (auto p : Lengths(prefill)) cases.push_back({p, 0, depth, 1});
        }
        if (const auto decode = spec["decode"]) {
            for (auto d : Lengths(decode)) cases.push_back({0, d, depth, 1});
        }
        if (const auto e2e = spec["e2e"]) {
            if (!e2e.IsSequence()) throw std::invalid_argument("Expected a list of e2e pairs");
            for (const auto& pair : e2e) {
                if (!pair.IsSequence() || pair.size() != 2) {
                    throw std::invalid_argument("Expected e2e: [[prefill, decode], ...]");
                }
                cases.push_back({Length(pair[0]), Length(pair[1]), depth, 1});
            }
        }
    }
    return cases;
}

std::string Label(const ModelCase& test) {
    const auto p = std::to_string(test.prefill);
    const auto d = std::to_string(test.decode);
    if (!test.decode) return "prefill" + p;
    if (!test.prefill) return "decode" + d;
    return "e2e" + p + "+" + d;
}

void Latency(const Config& config) {
    const auto results = RunModelBench(config, LatencyCases(config.workload), false);
    if (results.empty()) throw std::runtime_error("No runnable cases for latency");
    if (config.profiling) return;
    const auto metadata = Metadata(config);
    Json rows = Json::array();
    std::ostringstream table;
    table << "| model                   |       size |   params | backend | depth | test           |                 t/s |\n"
          << "|:------------------------|-----------:|---------:|:--------|------:|:---------------|--------------------:|\n"
          << std::fixed << std::setprecision(2);
    for (const auto& [test, samples, model_load_ms] : results) {
        auto row = metadata;
        row["model_load_ms"] = model_load_ms;
        row["n_prompt"] = test.prefill;
        row["n_gen"] = test.decode;
        row["n_depth"] = test.depth;
        std::vector<std::int64_t> times;
        std::vector<double> rates;
        for (const auto& sample : samples) {
            times.push_back(sample.prefill_ns + sample.decode_ns);
            rates.push_back(1e9 * (test.prefill + test.decode) / times.back());
        }
        AddStats(row, times, rates);
        table << "| " << std::left << std::setw(23) << row.at("model_type").get<std::string>()
              << " | " << std::right << std::setw(6) << row.at("model_size").get<double>() / (1024 * 1024) << " MiB"
              << " | " << std::setw(6) << row.at("model_n_params").get<double>() / 1e6 << " M"
              << " | " << std::left << std::setw(7) << row.at("backends").get<std::string>()
              << " | " << std::right << std::setw(5) << test.depth << " | " << std::left << std::setw(14) << Label(test)
              << " | " << std::right << std::setw(9) << row.at("avg_ts").get<double>()
              << " ± " << std::setw(7) << row.at("stddev_ts").get<double>() << " |\n";
        rows.push_back(std::move(row));
    }
    WriteReport(config, "latency", table.str(), rows);
}

} // namespace
} // namespace mtensor::bench

int main(int argc, char** argv) {
    using namespace mtensor::bench;
    try {
        Latency(LoadConfig(argc, argv, "latency"));
    } catch (const std::exception& error) {
        std::cerr << "latency: " << error.what() << '\n';
        return 1;
    }
}
