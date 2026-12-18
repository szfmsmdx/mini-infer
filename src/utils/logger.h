#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>

namespace mtensor {

class Logger {
public:
    Logger() = default;
    explicit Logger(const std::string& file_path);

    // 首次配置时开始计时，切换输出目标不重置时钟。空路径关闭文件输出。
    void configure_server(bool console, const std::filesystem::path& file_path);
    bool has_server_output() const;
    // 启动进度仅在服务模式下输出，离线调用不额外写文件。
    void progress(const std::string& message);
    void info(const std::string& message);
    void success(const std::string& message);
    void warn(const std::string& message);
    void error(const std::string& message);

private:
    void write(const char* level, const std::string& message, bool server_only = false);

    std::optional<std::chrono::steady_clock::time_point> server_start_;
    bool console_ = false;
    std::string file_path_ = ".log";
    std::ofstream file_;
    mutable std::mutex mutex_;
};

inline Logger logger;

}  // namespace mtensor
