#pragma once

#include <chrono>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>

namespace mtensor {

class Logger {
public:
    Logger() = default;
    explicit Logger(const std::string& file_path);

    // 服务进程启动时切换到终端输出，时间从切换时开始计算。
    void use_console();
    // 启动进度仅在终端模式下输出，离线调用不额外写文件。
    void progress(const std::string& message);
    void info(const std::string& message);
    void success(const std::string& message);
    void warn(const std::string& message);
    void error(const std::string& message);

private:
    void write(const char* level, const std::string& message, bool console_only = false);

    std::optional<std::chrono::steady_clock::time_point> console_start_;
    std::string file_path_ = ".log";
    std::ofstream file_;
    std::mutex mutex_;
};

inline Logger logger;

}  // namespace mtensor
