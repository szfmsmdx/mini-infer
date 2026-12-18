#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <httplib.h>
#include <nlohmann/json.hpp>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "server/server.h"
#include "core/profiler/metrics.h"
#include "core/runtime/memory.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/tokenizer/byte_tokenizer.h"
#include "utils/logger.h"

namespace {

using namespace mtensor;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

fs::path WriteCheckpoint(const fs::path& directory, Device device) {
    NoGradGuard no_grad;
    GPTConfig config{8, 4096, 8, 1, 1};
    config.eos_token_ids = {3};
    GPT model(config, Device::kCPU);
    // 残差直通，输出投影与词嵌入共享权重。a、b 重复自身，c 产生 EOS。
    for (auto& [name, weight] : model.named_parameters()) {
        weight.zero_();
        if (name == "final_norm.weight") weight.fill_(1.0f);
        if (name == "token_embedding.weight") {
            for (int i = 0; i < 8; ++i) weight[i][i].fill_(1.0f);
            // d (4) → 0xC2 (7) → 0xA2 (6)，两个生成 token 合成字符 ¢。
            weight[7][4].fill_(2.0f);
            weight[6][7].fill_(8.0f);
        }
    }
    model.save(directory / "model");
    ByteTokenizer("\nabcde\xc2\xa2").save(directory / "tokenizer");
    const auto config_path = directory / "server.yaml";
    const auto ratio = 1048576.0 / static_cast<double>(AvailableDeviceMemoryBytes(device));
    std::ofstream(directory / "profile.yaml") << "metrics: {enabled: true}\n";
    std::ofstream(config_path) << "server: {port: 0}\nprofile: profile.yaml\n"
                               << "model_spec:\n  base_model: {model_dir: model, tokenizer_dir: tokenizer}\n"
                               << "setting:\n  device: " << (device == Device::kCUDA ? "cuda" : "cpu") << "\n"
                               << "  generation: {max_new_token: 3}\n"
                               << "  scheduler:\n    max_batch_size: 2\n    max_batched_tokens: 4096\n"
                               << "    block_manager: {block_size: 4, kv_cache_ratio: " << ratio << "}\n";
    return config_path;
}

std::vector<RequestResult> ReadAll(const std::shared_ptr<Response>& response) {
    std::vector<RequestResult> all, results;
    for (;;) {
        Check(response->wait_for(results, 5s), "Timed out waiting for inference");
        all.insert(all.end(), results.begin(), results.end());
        if (all.back().is_finished()) return all;
    }
}

void CheckAsyncEngine(const fs::path& config_path, profile::Metrics& metrics) {
    const auto root = ReadYamlConfig(config_path);
    const auto inference_config = LoadInferenceConfig(GetNode(root, "setting"));
    const auto model_config = LoadModelConfig(GetNode(root, "model_spec"), config_path);
    AsyncEngine engine(inference_config, model_config, &metrics);
    Check(engine.is_running(), "Engine ready for requests after startup");
    const auto slow = engine.submit({1}, 3);
    const auto other = ReadAll(engine.submit({2}, 1));
    Check(other.back().status == RequestStatus::kSuccess && other.back().token_id == 2, "Independent response");
    const auto results = ReadAll(slow);
    const auto id = results.front().req_id;
    Check(id && id != other.front().req_id && results.front().status == RequestStatus::kWaiting, "Request IDs");
    Check(results.size() == 4 && results.back().status == RequestStatus::kSuccess, "Last token and success");
    for (std::size_t i = 1; i < results.size(); ++i) {
        Check(results[i].req_id == id && results[i].token_id == 1, "Lost or misrouted token");
    }
    const auto rejected = ReadAll(engine.submit({8}, 1));
    Check(rejected.size() == 1 && !rejected.front().req_id && rejected.front().status == RequestStatus::kError &&
              !rejected.front().error_message.empty(),
          "Admission failure without a request ID");
    const auto stats = metrics.snapshot();
    Check(stats.engine_up && stats.completed == 2 && stats.generated == 4 && stats.rejected == 1 &&
              !stats.scheduling_failures && !stats.engine_failures,
          "Admission errors must be distinct from scheduling and engine failures");

    const auto cancelled = engine.submit({1}, 4095);
    engine.cancel(cancelled);
    engine.cancel(cancelled);
    Check(ReadAll(cancelled).back().status == RequestStatus::kCancelled, "Cancel by handle before consuming the ID");
    const auto running = engine.submit({1}, 4095);
    std::vector<RequestResult> batch;
    Check(running->wait_for(batch, 5s) && batch.front().req_id, "Expected a request ID before cancellation");
    engine.cancel(running);
    const auto stopped = ReadAll(running);
    Check(stopped.back().status == RequestStatus::kCancelled && stopped.back().req_id == batch.front().req_id,
          "Cancel an admitted request");
    const auto active = engine.submit({2}, 4095);
    const auto second = engine.submit({1}, 4095);
    Check(active->wait_for(batch, 5s) && batch.front().req_id, "Expected an accepted request");
    const auto active_id = batch.front().req_id;
    Check(second->wait_for(batch, 5s) && batch.front().req_id, "Expected a second accepted request");
    const auto second_id = batch.front().req_id;
    engine.stop();
    Check(!engine.is_running(), "Stopped engine must report unavailable");
    const auto first_stop = ReadAll(active).back();
    const auto second_stop = ReadAll(second).back();
    Check(first_stop.status == RequestStatus::kCancelled && first_stop.req_id == active_id &&
              second_stop.status == RequestStatus::kCancelled && second_stop.req_id == second_id,
          "Shutdown must route each cancellation to its own reader");
    Check(!active->wait_for(batch, 0ms) && !second->wait_for(batch, 0ms) && batch.empty(), "Duplicate terminal result");
    bool refused = false;
    try {
        engine.submit({1}, 1);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    Check(refused, "A stopped engine cannot accept new requests");
}

std::string Generate(int port, const std::string& body) {
    httplib::Client client("127.0.0.1", port);
    const auto response = client.Post("/generate", body, "application/json");
    Check(response && response->status == 200 && response->get_header_value("Content-Type") == "text/event-stream",
          "Expected a successful SSE response");
    std::istringstream stream(response->body);
    std::string event, data, separator, text;
    bool done = false;
    while (std::getline(stream, event)) {
        Check(!done && std::getline(stream, data) && data.find("data: ") == 0 &&
                  std::getline(stream, separator) && separator.empty(),
              "Invalid SSE framing or data after done");
        const auto payload = nlohmann::json::parse(data.substr(6));
        if (event == "event: done") {
            done = true;
        } else {
            Check(event == "event: text", "Unexpected SSE event");
            text += payload.at("text").get<std::string>();
        }
    }
    Check(done, "Missing done event");
    return text;
}

void CheckOnlineMetrics(Server& server, int port) {
    // 先缓存 16 个 token，再提交共享前缀的 30 个 token。第二条只计算 14 个，生成 3 个。
    const std::string prefix(16, 'a');
    const auto warmup = nlohmann::json{{"prompt", prefix}, {"max_new_token", 0}}.dump();
    Check(Generate(port, warmup).empty(), "Expected prefill only");
    server.log_stats(true);
    const auto request = nlohmann::json{{"prompt", prefix + std::string(14, 'b')}}.dump();
    Check(Generate(port, request) == "bbb", "Prefix reuse must preserve sampled output");
    server.log_stats(true);

    httplib::Client client("127.0.0.1", port);
    const auto response = client.Get("/metrics");
#ifdef ENABLE_METRICS
    Check(response && response->status == 200, "Metrics endpoint must be available when enabled");
    // 两次日志刷新都不能清零 Prometheus：实际 Prefill 为 16 + 14，首个输出 token 来自 Prefill。
    for (const auto* sample : {"engine_up 1", "requests_completed_total 2", "requests_running 0", "requests_waiting 0",
                               "kv_blocks_used 0", "prefill_tokens_total 30", "prefix_hit_tokens_total 16",
                               "decode_tokens_total 2", "generated_tokens_total 3", "ttft_seconds_count 1",
                               "itl_seconds_count 2", "ttft_seconds_bucket{le=\"+Inf\"} 1", "itl_seconds_bucket{le=\"+Inf\"} 2"}) {
        Check(response->body.find(std::string("\nmini_infer_") + sample + "\n") != std::string::npos, sample);
    }
#else
    Check(response && response->status == 404, "A build without metrics must not register /metrics");
#endif
}

int CheckServer(const fs::path& config_path) {
    Server server(config_path);
    const int port = server.bind();
    Check(port > 0, "Cannot bind loopback port");
    auto listener = std::async(std::launch::async, [&] { return server.listen(); });
    try {
        CheckOnlineMetrics(server, port);
        auto a = std::async(std::launch::async, Generate, port, R"({"prompt":"a"})");
        auto b = std::async(std::launch::async, Generate, port, R"({"prompt":"b","max_new_token":2})");
        Check(a.get() == "aaa" && b.get() == "bb", "Concurrent streams and generation limits");
        Check(Generate(port, R"({"prompt":"c"})").empty(), "EOS must end the stream without text");
        Check(Generate(port, R"({"prompt":"d","max_new_token":2})") == "\xc2\xa2", "UTF-8 across tokens");
        Check(Generate(port, R"({"prompt":"d","max_new_token":1})") == "\xef\xbf\xbd", "Incomplete UTF-8 at end");
        Check(Generate(port, R"({"prompt":"\n","max_new_token":1})") == "\n", "SSE must escape newlines");

        httplib::Client client("127.0.0.1", port);
        const auto health = client.Get("/health?probe=private-query");
        Check(health && health->status == 200 && nlohmann::json::parse(health->body).at("status") == "healthy",
              "Health endpoint must report a running engine");
        const auto missing = client.Get("/missing");
        Check(missing && missing->status == 404, "Unregistered path must return HTTP 404");
        for (const auto* body : {"{", "{}", R"({"prompt":""})", R"({"prompt":"z"})",
                                 R"({"prompt":"private-prompt","max_new_token":-1})", R"({"prompt":"a","max_new_token":1.5})"}) {
            const auto response = client.Post("/generate", body, "application/json");
            Check(response && response->status == 400 && nlohmann::json::parse(response->body).contains("error"),
                  "Invalid request must return HTTP 400");
        }
        const auto oversized = nlohmann::json{{"prompt", std::string(4097, 'a')}}.dump();
        const auto rejected = client.Post("/generate", oversized, "application/json");
        Check(rejected && rejected->body.find("event: error\n") == 0 && rejected->body.find("event: done") == std::string::npos,
              "Engine admission error must terminate only its stream");

        httplib::Client disconnect("127.0.0.1", port);
        std::string received;
        const auto aborted = disconnect.Post("/generate", httplib::Headers{}, R"({"prompt":"a","max_new_token":4095})",
                                             "application/json", [&](const char* data, std::size_t length) {
                                                 received.append(data, length);
                                                 return received.find("\n\n") == std::string::npos;
                                             });
        Check(!aborted && received.find("event: text\n") == 0, "Client can stop reading after the first event");
        Check(Generate(port, R"({"prompt":"b"})") == "bbb", "Service remains available after errors and disconnects");
    } catch (...) {
        server.stop();
        throw;
    }
    server.stop();
    Check(listener.get(), "HTTP listener failed");
    return port;
}

void CheckStartup(const fs::path& config_path, Device device) {
    std::ostringstream log;
    auto* previous = std::clog.rdbuf(log.rdbuf());
    try {
        const auto invalid = config_path.parent_path() / "invalid.yaml";
        std::ofstream(invalid) << "server: {port: 65536}\n";
        bool rejected = false;
        try {
            Server server(invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        Check(rejected && log.str().find("Ready at") == std::string::npos && log.str().find("HEALTHY") == std::string::npos,
              "Invalid startup must not announce readiness");
        log.str("");
        const auto port = CheckServer(config_path);
        const auto output = log.str();
        const auto ready = "Ready at http://127.0.0.1:" + std::to_string(port) + "  POST /generate";
        const auto health = "HEALTHY | GET http://127.0.0.1:" + std::to_string(port) + "/health";
        const auto* expected_device = device == Device::kCUDA ? "device=cuda" : "device=cpu";
        std::size_t position = 0;
        for (const auto* stage : {"[INFO] [+", "mini-infer", "██", "▄", "▀",
                                  "Reading configuration", "mini_infer_gpt",
                                  expected_device, "dtype=float32", "Tokenizer |", "max_seq_len=4096", "Loading weights",
                                  "profiling prefill", "prefill_peak=", "kv_budget=", "KV cache |", "Inference thread started",
                                  ready.c_str(), health.c_str()}) {
            position = output.find(stage, position);
            Check(position != std::string::npos, stage);
        }
        Check(output.find("[OK]") == std::string::npos && output.find("HTTP | 127.0.0.1:") != std::string::npos,
              "Expected the client address in the HTTP access log");
        Check(output.find("\"GET /health HTTP/1.1\" 200") != std::string::npos &&
                  output.find("\"GET /missing HTTP/1.1\" 404 | Not Found") != std::string::npos &&
                  output.find("\"POST /generate HTTP/1.1\" 200") != std::string::npos,
              "Log health checks, unknown paths and generation requests");
        Check(output.find("400 | Invalid JSON") != std::string::npos &&
                  output.find("400 | max_new_token must be a non-negative integer") != std::string::npos,
              "Log invalid request reasons");
        Check(output.find("private-query") == std::string::npos && output.find("private-prompt") == std::string::npos,
              "Request contents must stay out of access logs");
        Check(output.find("tokens=0 | Prompt exceeds the context limit") != std::string::npos,
              "Log the stream error separately from the HTTP status");
        Check(output.find("prompt=30 cached=16 hit=53.3% tokens=3 | done") != std::string::npos &&
                  output.find("KV usage: 0.0% | Prefix hit: 53.3%") != std::string::npos,
              "Request and engine logs must agree on the isolated prefix-hit window");
    } catch (...) {
        std::clog.rdbuf(previous);
        throw;
    }
    std::clog.rdbuf(previous);
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc == 3 && std::string(argv[1]) == "--write-checkpoint") {
        WriteCheckpoint(argv[2], Device::kCPU);
        return 0;
    }
    Device device = Device::kCPU;
#ifdef ENABLE_CUDA
    if (argc == 2 && std::string(argv[1]) == "cuda") {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) return 1;
        device = Device::kCUDA;
    }
#endif
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const char* prefix = device == Device::kCUDA ? "mini-infer-online-cuda-" : "mini-infer-online-cpu-";
    const auto directory = fs::temp_directory_path() / (prefix + std::to_string(stamp));
    if (!fs::create_directory(directory)) return 1;
    int result = 0;
    try {
        logger.configure_server(true, {});
        const auto config_path = WriteCheckpoint(directory, device);
        profile::Metrics metrics(true);
        CheckAsyncEngine(config_path, metrics);
        const auto stopped = metrics.snapshot();
        Check(!stopped.engine_up && !stopped.engine_failures && !stopped.running && !stopped.waiting &&
                  stopped.cancelled == 4,
              "Normal shutdown must publish all cancellations once and mark the engine down");
        CheckStartup(config_path, device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    fs::remove_all(directory);
    return result;
}
