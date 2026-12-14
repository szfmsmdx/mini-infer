#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <httplib.h>

#include "mini_infer/inference/async_engine.h"
#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

class Server {
public:
    explicit Server(const std::filesystem::path& config_path);

    // 先绑定端口，再进入阻塞的监听循环。端口为 0 时由系统分配。
    int bind();
    bool listen();
    void stop();

private:
    void generate(const httplib::Request& request, httplib::Response& response);

    std::string host_ = "127.0.0.1";
    int port_ = 8080;
    std::size_t max_new_token_ = 0;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<AsyncEngine> engine_;
    httplib::Server http_;
};

} // namespace mtensor
