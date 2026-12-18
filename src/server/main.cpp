#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>

#include "server/server.h"
#include "core/profiler/profiler.h"
#include "utils/logger.h"

namespace {
// 信号处理函数只设置无锁原子标志，避免在信号中断持锁线程时再次加锁。
static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> stopping{false};

void RequestStop(int) {
    stopping = true;
}
} // namespace

int main(int argc, char** argv) {
    mtensor::logger.configure_server(true, {});
    if (argc != 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        mtensor::logger.error(std::string("Usage: ") + argv[0] + " --config <config.yaml>");
        return 1;
    }
    try {
        mtensor::profile::Initialize();
        mtensor::Server server(argv[2]);
        const auto port = server.bind();
        if (port < 0) throw std::runtime_error("Cannot bind HTTP server");
        std::signal(SIGINT, RequestStop);
        std::signal(SIGTERM, RequestStop);
        // listen() 会阻塞，交给独立线程执行。主线程收到退出信号或发现监听结束后统一停服。
        auto listener = std::async(std::launch::async, [&] { return server.listen(); });
        while (!stopping && listener.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
            server.log_stats();
        }
        server.stop();
        if (!listener.get() && !stopping) throw std::runtime_error("HTTP listener failed");
        server.log_stats(true);
        mtensor::logger.info("Server | HTTP listener stopped");
    } catch (const std::exception& error) {
        // 关闭常规日志时，启动失败仍要把原因写到 stderr。
        if (!mtensor::logger.has_server_output()) mtensor::logger.configure_server(true, {});
        mtensor::logger.error(std::string("Server | ") + error.what());
        return 1;
    }
}
