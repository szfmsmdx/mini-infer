#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <ostream>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "utils/logger.h"

namespace mtensor {
namespace {

// 测试或调用方替换了 clog 的缓冲区时，仍通过该缓冲区写入原始 UTF-8。
const auto* const original_log_buffer = std::clog.rdbuf();

std::ofstream OpenLogFile(const std::filesystem::path& path) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::app);
    if (!file) throw std::runtime_error("Cannot open log file: " + path.u8string());
    return file;
}

std::string FormatServerLine(std::string_view level, const std::string& elapsed, const std::string& message, bool color) {
    const bool highlight = level == "SUCCESS";
    const auto tag = "[" + std::string(highlight ? "INFO" : level) + "]";
    if (!color) return tag + " " + elapsed + " " + message + "\n";
    const char* style = "\x1b[32m";
    if (level == "WARN") style = "\x1b[33m";
    if (level == "ERROR") style = "\x1b[31m";
    if (highlight) style = "\x1b[1;32m";
    const auto prefix = style + tag + "\x1b[0m \x1b[90m" + elapsed + "\x1b[0m ";
    if (highlight) return prefix + style + message + "\x1b[0m\n";
    return prefix + message + "\n";
}

void WriteConsoleLine(const char* level, const std::string& elapsed, const std::string& message) {
    const bool direct = std::clog.rdbuf() == original_log_buffer;
#ifdef _WIN32
    const HANDLE handle = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    if (direct && GetConsoleMode(handle, &mode)) {
        // WriteConsoleW 绕过当前控制台代码页。VT 仅用于颜色，禁用后仍能显示 Unicode。
        constexpr DWORD flags = ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        const bool color = GetEnvironmentVariableW(L"NO_COLOR", nullptr, 0) <= 1;
        const bool enabled = (mode & flags) == flags;
        const bool changed = color && !enabled && SetConsoleMode(handle, mode | flags);
        const auto line = FormatServerLine(level, elapsed, message, color && (enabled || changed));
        std::wstring wide(line.size(), L'\0');
        const int size = MultiByteToWideChar(CP_UTF8, 0, line.data(), static_cast<int>(line.size()),
                                             wide.data(), static_cast<int>(wide.size()));
        DWORD written = 0;
        const bool ok = size > 0 && WriteConsoleW(handle, wide.data(), static_cast<DWORD>(size), &written, nullptr);
        if (changed) SetConsoleMode(handle, mode);
        if (ok) return;
    }
    const bool use_color = false;
#else
    const char* no_color = std::getenv("NO_COLOR");
    const bool use_color = direct && (!no_color || !*no_color) && isatty(STDERR_FILENO);
#endif
    std::clog << FormatServerLine(level, elapsed, message, use_color) << std::flush;
}

} // namespace

Logger::Logger(const std::string& file_path)
    : file_path_(file_path) {
    if (file_path.empty()) {
        throw std::invalid_argument("Logger file path must not be empty");
    }
}

void Logger::use_console() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) file_.close();
    server_start_ = std::chrono::steady_clock::now();
    console_ = true;
}

void Logger::configure_server(bool console, const std::filesystem::path& file_path) {
    std::lock_guard<std::mutex> lock(mutex_);
    // 先打开文件，路径无效时仍可用原来的终端报告启动错误。
    file_ = file_path.empty() ? std::ofstream{} : OpenLogFile(file_path);
    if (!server_start_) server_start_ = std::chrono::steady_clock::now();
    console_ = console;
}

void Logger::progress(const std::string& message) {
    write("INFO", message, true);
}

void Logger::info(const std::string& message) {
    write("INFO", message);
}

void Logger::success(const std::string& message) {
    write("SUCCESS", message);
}

void Logger::warn(const std::string& message) {
    write("WARN", message);
}

void Logger::error(const std::string& message) {
    write("ERROR", message);
}

void Logger::write(const char* level, const std::string& message, bool server_only) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (server_start_) {
        if (!console_ && !file_.is_open()) return;
        const auto elapsed = std::chrono::steady_clock::now() - *server_start_;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        const auto stamp = "[+" + std::to_string(ms) + " ms]";
        if (console_) WriteConsoleLine(level, stamp, message);
        if (file_.is_open()) {
            file_ << FormatServerLine(level, stamp, message, false) << std::flush;
            if (!file_) {
                file_.close();
                std::cerr << "[ERROR] Server log write failed; file logging disabled\n";
            }
        }
        return;
    }
    if (server_only) return;
    if (!file_.is_open()) file_ = OpenLogFile(file_path_);
    file_ << '[' << level << "] " << message << std::endl;
    if (!file_) {
        throw std::runtime_error("Logger output failed");
    }
}

} // namespace mtensor
