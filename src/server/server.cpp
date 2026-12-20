#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

#include "server/server.h"
#include "core/profiler/profiler.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/tensor/dtype.h"
#include "mini_infer/io/tokenizer_loader.h"
#include "utils/logger.h"

namespace mtensor {
namespace {

using Json = nlohmann::json;

constexpr char kLogo[] = R"(mini-infer
              ██           ██        ██            ▄████
  ▄▄ ▄▄  ▄▄   ▄▄  ▄▄ ▄▄▄   ▄▄        ▄▄  ▄▄ ▄▄▄   ▄██▄▄    ▄▄▄▄▄   ▄▄ ▄▄▄
 ██▀▀██▀▀██  ██  ██▀▀▀██  ██  ▄▄▄▄  ██  ██▀▀▀██  ▀██▀▀   ██▀▀▀██  ███▀▀▀
▄█▀ ▄█▀ ▄█▀ ▄█▀ ▄█▀  ▄█▀ ▄█▀  ▀▀▀▀ ▄█▀ ▄█▀  ▄█▀  ▄█▀    ▄█▀▀▀▀▀▀ ▄█▀
██  ██  ██  ██  ██   ██  ██        ██  ██   ██   ██     ▀█████▀  ██
)";

std::string ClientAddress(const httplib::Request& request) {
    const auto& ip = request.remote_addr;
    return (ip.find(':') == std::string::npos ? ip : "[" + ip + "]") + ":" + std::to_string(request.remote_port);
}

void LogAccess(const httplib::Request& request, const httplib::Response& response) {
    // 只记录路径，省略查询串、请求头和正文。转义路径中的控制字符。
    const auto line = request.method + " " + request.path + " " + request.version;
    std::ostringstream message;
    message << "HTTP | " << ClientAddress(request) << " "
            << Json(line).dump(-1, ' ', false, Json::error_handler_t::replace) << " " << response.status;
    if (response.status >= 400) {
        const auto* reason = response.user_data.get<std::string>("error");
        message << " | " << (reason ? *reason : httplib::status_message(response.status));
    }
    if (response.status >= 500)
        logger.error(message.str());
    else if (response.status >= 400)
        logger.warn(message.str());
    else
        logger.info(message.str());
}

void SendError(httplib::Response& response, int status, const std::string& message) {
    response.status = status;
    response.user_data.set("error", message);
    response.set_content(Json{{"error", message}}.dump(), "application/json");
}

std::vector<ChatMessage> ReadMessages(const Json& body) {
    const auto messages = body.find("messages");
    if (messages == body.end() || !messages->is_array()) throw std::invalid_argument("Expected a messages array");
    std::vector<ChatMessage> result;
    result.reserve(messages->size());
    for (const auto& message : *messages) {
        const auto role = message.find("role");
        const auto content = message.find("content");
        if (role == message.end() || !role->is_string() || content == message.end() || !content->is_string()) {
            throw std::invalid_argument("Each message must have a string role and content");
        }
        result.push_back({role->get<std::string>(), content->get<std::string>()});
    }
    return result;
}

bool SendEvent(httplib::DataSink& sink, const std::string& event, const Json& data) {
    profile::Scope scope(profile::Tag::SendResponse);
    const auto json = data.dump(-1, ' ', false, Json::error_handler_t::replace);
    const auto frame = "event: " + event + "\ndata: " + json + "\n\n";
    return sink.write(frame.data(), frame.size());
}

// 一个 token 可能在 UTF-8 字符中间结束。只暂存末尾尚未收齐的字节。
std::size_t Utf8PrefixSize(const std::string& text) {
    for (std::size_t count = 1; count <= 3 && count <= text.size(); ++count) {
        const auto byte = static_cast<unsigned char>(text[text.size() - count]);
        if ((byte & 0xc0) == 0x80) continue;
        if (byte < 0xc2 || byte > 0xf4) break;
        const std::size_t length = byte < 0xe0 ? 2 : (byte < 0xf0 ? 3 : 4);
        if (count < length) return text.size() - count;
        break;
    }
    return text.size();
}

} // namespace

Server::Server(const std::filesystem::path& config_path) {
    const auto root = ReadYamlConfig(config_path);
    bool console = true;
    std::filesystem::path log_file;
    int interval_s = 10;
    if (const auto server = root["server"]) {
        if (const auto host = server["host"]) host_ = host.as<std::string>();
        if (const auto port = server["port"]) port_ = port.as<int>();
        if (const auto log = server["logging"]) {
            if (!log.IsMap()) throw std::invalid_argument("server.logging must be a mapping");
            if (const auto value = log["console"]) console = value.as<bool>();
            if (const auto file = log["file"]; file && !file.IsNull()) log_file = ReadPath(log, "file", config_path);
            if (const auto seconds = log["stats_interval_s"]) interval_s = seconds.as<int>();
            if (interval_s < 0) throw std::invalid_argument("server.logging.stats_interval_s must be nonnegative");
        }
    }
    if (host_.empty() || port_ < 0 || port_ > 65535) throw std::invalid_argument("Invalid server host or port");
    logger.configure_server(console, log_file);
    log_enabled_ = logger.has_server_output();
    if (log_enabled_) {
        logger.progress(kLogo);
        logger.progress("Server | Reading configuration from " + config_path.u8string());
    }

    const auto inference_config = LoadInferenceConfig(GetNode(root, "setting"));
    const auto model_spec = GetNode(root, "model_spec");
    const auto model_config = LoadModelConfig(model_spec, config_path);
    const auto common_model_config = GetCommonModelConfig(model_config);
    if (log_enabled_) {
        std::ostringstream message;
        message << "Model | " << common_model_config.model_type
                << "  device=" << (inference_config.device == Device::kCUDA ? "cuda" : "cpu")
                << "  dtype=" << dtype_name(common_model_config.dtype)
                << "  layers=" << common_model_config.layers << "  vocab_size=" << common_model_config.vocab_size;
        logger.progress(message.str());
    }
    const auto base = GetNode(model_spec, "base_model");
    const auto tokenizer_dir = base["tokenizer_dir"] ? ReadPath(base, "tokenizer_dir", config_path)
                                                     : common_model_config.model_dir;
    if (log_enabled_) logger.progress("Tokenizer | Loading from " + tokenizer_dir.u8string());
    tokenizer_ = LoadTokenizer(tokenizer_dir);
    if (tokenizer_->vocab_size() != common_model_config.vocab_size) {
        throw std::invalid_argument("Tokenizer vocabulary differs from model config");
    }
    max_new_token_ = inference_config.max_new_token;
    const bool periodic_log = interval_s > 0 && log_enabled_;
    bool prometheus = false;
#ifdef ENABLE_METRICS
    if (root["profile"]) {
        const auto config = ReadYamlConfig(ReadPath(root, "profile", config_path));
        if (const auto metrics = config["metrics"]) prometheus = GetNode(metrics, "enabled").as<bool>();
    }
    if (prometheus) {
        http_.Get("/metrics", [this](const httplib::Request&, httplib::Response& response) {
            response.set_header("Cache-Control", "no-store");
            response.set_content(metrics_->render_prometheus(), "text/plain; version=0.0.4; charset=utf-8");
        });
    }
#endif
    if (periodic_log || prometheus) metrics_ = std::make_unique<profile::Metrics>(prometheus);
    engine_ = std::make_unique<AsyncEngine>(inference_config, model_config, metrics_.get());
    if (periodic_log) engine_log_.emplace(std::chrono::seconds(interval_s));
    if (log_enabled_) {
        logger.progress("AsyncEngine | Inference thread started");
        http_.set_logger(LogAccess);
    }
    // 关闭终端日志时，启动器仍需得到实际绑定的端口（含 port: 0）。
    const bool notify_launcher = !console && std::getenv("MINI_INFER_PROFILE");
    if (log_enabled_ || notify_launcher) {
        http_.set_start_handler([this, notify_launcher] {
            if (!engine_->is_running()) return;
            const auto host = host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]";
            const auto url = "http://" + host + ":" + std::to_string(port_);
            const auto ready = "HEALTHY | GET " + url + "/health";
            if (log_enabled_) {
                logger.progress("Server | Ready at " + url + "  POST /generate, /chat (SSE)");
                logger.success(ready);
            }
            if (notify_launcher) std::cout << ready << std::endl;
        });
    }
    http_.Get("/health", [this](const httplib::Request&, httplib::Response& response) {
        const bool healthy = engine_->is_running();
        response.status = healthy ? 200 : 503;
        response.set_header("Cache-Control", "no-store");
        response.set_content(Json{{"status", healthy ? "healthy" : "unavailable"}}.dump(), "application/json");
    });
    const auto handler = [this](const httplib::Request& request, httplib::Response& response) {
        generate(request, response);
    };
    http_.Post("/generate", handler);
    http_.Post("/chat", handler);
}

int Server::bind() {
    if (log_enabled_) logger.progress("Server | Binding host=" + host_ + " port=" + std::to_string(port_));
    if (port_ == 0) {
        port_ = http_.bind_to_any_port(host_);
    } else if (!http_.bind_to_port(host_, port_)) {
        return -1;
    }
    return port_;
}

bool Server::listen() {
    return http_.listen_after_bind();
}

void Server::stop() {
    engine_->stop();
    http_.stop();
}

void Server::log_stats(bool flush) {
    if (engine_log_) engine_log_->poll(*metrics_, flush);
}

void Server::generate(const httplib::Request& request, httplib::Response& response) {
    // 校验请求参数。未指定 max_new_token 时使用服务端默认值。
    const auto body = Json::parse(request.body, nullptr, false);
    if (body.is_discarded()) return SendError(response, 400, "Invalid JSON");
    auto max_new_token = max_new_token_;
    if (const auto limit = body.find("max_new_token"); limit != body.end()) {
        if (!limit->is_number_unsigned() || limit->get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
            return SendError(response, 400, "max_new_token must be a non-negative integer");
        }
        max_new_token = limit->get<std::size_t>();
    }

    // 对话先按模型模板渲染。两条路径都只编码一次，提交完整的 token 序列。
    std::vector<std::int32_t> token_ids;
    try {
        profile::Scope scope(profile::Tag::Tokenize);
        if (request.path == "/chat") {
            const auto prompt = tokenizer_->apply_chat_template(ReadMessages(body));
            token_ids = tokenizer_->encode(prompt);
        } else {
            const auto prompt = body.find("prompt");
            if (prompt == body.end() || !prompt->is_string()) {
                return SendError(response, 400, "Expected a JSON object with a string prompt");
            }
            token_ids = tokenizer_->encode(prompt->get_ref<const std::string&>());
        }
    } catch (const std::invalid_argument& error) {
        return SendError(response, 400, error.what());
    }
    if (token_ids.empty()) return SendError(response, 400, "Prompt is empty");
    const auto prompt_length = token_ids.size();

    // submit 入队后立即返回，后续由 SSE 回调从 stream 读取本请求的推理结果。
    std::shared_ptr<Response> stream;
    try {
        stream = engine_->submit(std::move(token_ids), max_new_token);
    } catch (const std::runtime_error& error) {
        return SendError(response, 503, error.what());
    }

    response.set_header("Cache-Control", "no-cache");
    response.set_header("X-Accel-Buffering", "no");
    // HTTP 状态在开始写流前已经确定，生成结果另记一次。
    const auto log_prefix = log_enabled_ ? "SSE | " + ClientAddress(request) + " POST " + request.path : std::string{};
    response.set_chunked_content_provider(
        "text/event-stream",
        // httplib 反复调用此回调。等待超时只检查连接，不限制推理时长。
        [this, stream, log_prefix, results = std::vector<RequestResult>{},
         text = std::string{}, stats = RequestStats{prompt_length}](std::size_t, httplib::DataSink& sink) mutable {
            {
                profile::Scope scope(profile::Tag::WaitResponse);
                if (!stream->wait_for(results, std::chrono::milliseconds(100))) return sink.is_writable();
            }

            // 一次可能取到多轮结果，按生成顺序合并解码。
            std::vector<std::int32_t> tokens;
            for (const auto& result : results) {
                if (log_enabled_) stats.record(result);
                if (result.token_id) tokens.push_back(*result.token_id);
            }
            if (!tokens.empty()) text += tokenizer_->decode(tokens);

            // 流中暂存末尾不完整的 UTF-8 字节，收到终态时发完剩余文本。
            const auto& last = results.back();
            const auto length = last.is_finished() ? text.size() : Utf8PrefixSize(text);
            if (length != 0) {
                if (!SendEvent(sink, "text", {{"text", text.substr(0, length)}})) return false;
                text.erase(0, length);
            }
            if (!last.is_finished()) return true;

            // 终态可能携带最后一个 token，发完文本后再发送 done 或 error。
            const auto summary = [&] {
                auto line = log_prefix;
                if (last.req_id) line += " req_id=" + std::to_string(*last.req_id);
                return line + " " + stats.summary();
            };
            if (last.status == RequestStatus::kSuccess) {
                if (!SendEvent(sink, "done", Json::object())) return false;
                if (log_enabled_) logger.info(summary() + " | done");
            } else {
                const auto message = last.status == RequestStatus::kCancelled ? "Request cancelled" : last.error_message;
                if (!SendEvent(sink, "error", {{"error", message}})) return false;
                if (log_enabled_) logger.warn(summary() + " | " + message);
            }
            sink.done();
            return true;
        },
        // success 表示 HTTP 流是否正常发完。连接中断时通知引擎取消请求。
        [this, stream, log_prefix](bool success) {
            if (!success) {
                engine_->cancel(stream);
                if (log_enabled_) logger.warn(log_prefix + " | stream interrupted");
            }
        });
}

} // namespace mtensor
