#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <httplib.h>

#include "mini_infer/inference/async_engine.h"
#include "mini_infer/tokenizer/tokenizer.h"
#include "server/stats_log.h"

namespace mtensor {

class Server {
public:
    explicit Server(const std::filesystem::path& config_path);

    // 先绑定端口，再进入阻塞的监听循环。端口为 0 时由系统分配。
    int bind();
    bool listen();
    void stop();
    void log_stats(bool flush = false);

private:
    void generate(const httplib::Request& request, httplib::Response& response);

    std::string host_ = "127.0.0.1";
    int port_ = 8080;
    bool log_enabled_ = true;
    std::size_t max_new_token_ = 0;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<profile::Metrics> metrics_; // 生命周期覆盖 HTTP 回调和推理线程。
    std::optional<EngineLog> engine_log_;
    std::unique_ptr<AsyncEngine> engine_;
    httplib::Server http_;
};

} // namespace mtensor
