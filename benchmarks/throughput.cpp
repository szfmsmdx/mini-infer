#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "bench_common.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor::bench {
namespace {

std::vector<ModelCase> FixedCases(const YAML::Node& spec) {
    const auto prefill = Lengths(GetNode(spec, "prefill"));
    const auto decode = Lengths(GetNode(spec, "decode"));
    const auto batches = Lengths(GetNode(spec, "batch_size"));
    std::vector<ModelCase> cases;
    for (auto p : prefill) {
        for (auto d : decode) {
            for (auto b : batches) cases.push_back({p, d, 0, b});
        }
    }
    return cases;
}

std::vector<ContinuousCase> ContinuousCases(const YAML::Node& spec, bool ignore_eos) {
    const auto count = Length(GetNode(spec, "num_requests"));
    if (spec["ignore_eos"]) ignore_eos = spec["ignore_eos"].as<bool>();
    std::vector<ContinuousCase> cases;
    if (const auto fixed = spec["fixed"]) {
        const auto input = Length(GetNode(fixed, "input_length"));
        const auto output = Length(GetNode(fixed, "output_length"));
        cases.push_back({false, count, input, input, output, output, ignore_eos});
    }
    if (const auto random = spec["random"]) {
        const auto input = Lengths(GetNode(random, "input_length"));
        const auto output = Lengths(GetNode(random, "output_length"));
        if (input.size() != 2 || output.size() != 2 || input[0] > input[1] || output[0] > output[1]) {
            throw std::invalid_argument("Expected [min, max] lengths for random requests");
        }
        cases.push_back({true, count, input[0], input[1], output[0], output[1], ignore_eos});
    }
    if (cases.empty()) throw std::invalid_argument("continuous requires fixed or random requests");
    return cases;
}

Json FixedRow(const ModelResult& result, Json row) {
    const auto& test = result.test;
    const auto prompt = test.batch_size * test.prefill;
    const auto generation = test.batch_size * test.decode;
    row.update({
        {"mode", "fixed"},
        {"model_load_ms", result.model_load_ms},
        {"pp", test.prefill},
        {"tg", test.decode},
        {"pl", test.batch_size},
        {"n_kv", prompt + generation},
        {"is_pp_shared", 0},
    });
    std::vector<std::int64_t> times;
    double prefill_ns = 0, decode_ns = 0;
    std::vector<double> pp_rates, tg_rates, rates;
    for (const auto& sample : result.samples) {
        row["samples_pp_ns"].push_back(sample.prefill_ns);
        row["samples_tg_ns"].push_back(sample.decode_ns);
        prefill_ns += static_cast<double>(sample.prefill_ns);
        decode_ns += static_cast<double>(sample.decode_ns);
        times.push_back(sample.prefill_ns + sample.decode_ns);
        pp_rates.push_back(1e9 * prompt / sample.prefill_ns);
        tg_rates.push_back(1e9 * generation / sample.decode_ns);
        rates.push_back(1e9 * (prompt + generation) / times.back());
    }
    AddStats(row, times, rates);
    row["t_pp"] = prefill_ns / times.size() / 1e9;
    row["t_tg"] = decode_ns / times.size() / 1e9;
    row["t"] = (prefill_ns + decode_ns) / times.size() / 1e9;
    row["speed_pp"] = Mean(pp_rates);
    row["speed_tg"] = Mean(tg_rates);
    row["speed"] = row.at("avg_ts");
    return row;
}

Json ContinuousRow(const ContinuousResult& result, Json row) {
    const auto& test = result.test;
    row.update({
        {"mode", "continuous"},
        {"workload", test.random ? "random" : "fixed"},
        {"num_requests", test.num_requests},
        {"ignore_eos", test.ignore_eos},
        {"input_length", {test.min_input, test.max_input}},
        {"output_length", {test.min_output, test.max_output}},
    });
    std::vector<std::int64_t> times;
    std::vector<double> requests, output, total;
    for (const auto& sample : result.samples) {
        times.push_back(sample.elapsed_ns);
        row["input_tokens"].push_back(sample.input_tokens);
        row["output_tokens"].push_back(sample.output_tokens);
        requests.push_back(1e9 * test.num_requests / sample.elapsed_ns);
        output.push_back(1e9 * sample.output_tokens / sample.elapsed_ns);
        total.push_back(1e9 * (sample.input_tokens + sample.output_tokens) / sample.elapsed_ns);
    }
    AddStats(row, times, total);
    row["t"] = row.at("avg_ns").get<double>() / 1e9;
    row["requests_per_second"] = Mean(requests);
    row["output_ts"] = Mean(output);
    return row;
}

void Throughput(const Config& config) {
    std::vector<ModelCase> fixed;
    std::vector<ContinuousCase> continuous;
    const auto& spec = config.workload;
    if (config.mode != "continuous" && spec["fixed"]) fixed = FixedCases(spec["fixed"]);
    if (config.mode != "fixed" && spec["continuous"]) {
        continuous = ContinuousCases(spec["continuous"], config.inference_config.ignore_eos);
    }
    if (fixed.empty() && continuous.empty()) throw std::invalid_argument("No matching throughput workload");
    const auto batches = RunModelBench(config, fixed, true);
    const auto streams = RunContinuous(config, continuous);
    if (batches.empty() && streams.empty()) throw std::runtime_error("No runnable cases for throughput");
    if (config.profiling) return;
    const auto metadata = Metadata(config);
    Json rows = Json::array();
    std::ostringstream table;
    table << std::fixed << std::setprecision(6);
    if (!batches.empty()) {
        table << "| prefill | decode |  B |   N_KV | T_PREFILL s | S_PREFILL t/s | T_DECODE s | S_DECODE t/s |        T s |      S t/s |\n"
              << "|--------:|-------:|---:|-------:|------------:|--------------:|-----------:|-------------:|-----------:|-----------:|\n";
        for (const auto& batch : batches) {
            const auto row = FixedRow(batch, metadata);
            table << "| " << std::setw(7) << batch.test.prefill << " | " << std::setw(6) << batch.test.decode
                  << " | " << std::setw(2) << batch.test.batch_size << " | " << std::setw(6) << row.at("n_kv").get<std::size_t>()
                  << " | " << std::setprecision(6) << std::setw(11) << row.at("t_pp").get<double>()
                  << " | " << std::setprecision(2) << std::setw(13) << row.at("speed_pp").get<double>()
                  << " | " << std::setprecision(6) << std::setw(10) << row.at("t_tg").get<double>()
                  << " | " << std::setprecision(2) << std::setw(12) << row.at("speed_tg").get<double>()
                  << " | " << std::setprecision(6) << std::setw(10) << row.at("t").get<double>()
                  << " | " << std::setprecision(2) << std::setw(10) << row.at("speed").get<double>() << " |\n";
            rows.push_back(row);
        }
    }
    if (!streams.empty()) {
        if (!batches.empty()) table << '\n';
        table << "| continuous | requests |        T s |    req/s | output t/s |  total t/s |\n"
              << "|:-----------|---------:|-----------:|---------:|-----------:|-----------:|\n";
        for (const auto& stream : streams) {
            const auto row = ContinuousRow(stream, metadata);
            table << "| " << std::left << std::setw(10) << row.at("workload").get<std::string>()
                  << " | " << std::right << std::setw(8) << stream.test.num_requests
                  << " | " << std::setprecision(6) << std::setw(10) << row.at("t").get<double>()
                  << " | " << std::setprecision(2) << std::setw(8) << row.at("requests_per_second").get<double>()
                  << " | " << std::setw(10) << row.at("output_ts").get<double>()
                  << " | " << std::setw(10) << row.at("avg_ts").get<double>() << " |\n";
            rows.push_back(row);
        }
    }
    const auto name = config.mode.empty() ? "throughput" : "throughput-" + config.mode;
    WriteReport(config, name, table.str(), rows);
}

} // namespace
} // namespace mtensor::bench

int main(int argc, char** argv) {
    using namespace mtensor::bench;
    try {
        Throughput(LoadConfig(argc, argv, "throughput"));
    } catch (const std::exception& error) {
        std::cerr << "throughput: " << error.what() << '\n';
        return 1;
    }
}
