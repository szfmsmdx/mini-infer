#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "utils/logger.h"

namespace {

void Check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::string ReadFile(const std::filesystem::path& path) {
    std::ifstream input(path);
    Check(input.is_open(), "Could not open log file for verification");
    std::ostringstream contents;
    contents << input.rdbuf();
    return contents.str();
}

void TestSeparateFiles() {
    const std::filesystem::path directory = "logger_test_output";
    const std::filesystem::path engine_path = directory / "engine.log";
    const std::filesystem::path worker_path = directory / "worker.log";
    std::filesystem::remove(engine_path);
    std::filesystem::remove(worker_path);

    {
        mtensor::Logger engine(engine_path.string());
        mtensor::Logger worker(worker_path.string());
        engine.info("engine started");
        worker.warn("worker waiting");
        engine.error("engine stopped");
    }

    {
        mtensor::Logger engine(engine_path.string());
        engine.info("engine restarted");
    }
    Check(ReadFile(engine_path) ==
              "[INFO] engine started\n[ERROR] engine stopped\n[INFO] engine restarted\n",
          "Reopening a log file must append");
    Check(ReadFile(worker_path) == "[WARN] worker waiting\n", "Worker log contains wrong lines");

    std::filesystem::remove(engine_path);
    std::filesystem::remove(worker_path);
    std::filesystem::remove(directory);
}

void TestInvalidPath() {
    bool threw = false;
    try {
        mtensor::Logger invalid("");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Check(threw, "Empty log path must be rejected");
}

void TestServerOutputs() {
    const std::filesystem::path path = "logger_server_test.log";
    std::filesystem::remove(path);
    mtensor::Logger log(path.string());
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    try {
        log.progress("hidden");
        log.configure_server(true, {});
        log.progress("startup");
        log.info("ready");
        log.success("HEALTHY ██▄▀");
        log.warn("warning");
        log.error("failed");
        Check(!std::filesystem::exists(path), "Console output must not create a log file");

        log.configure_server(false, path);
        Check(log.has_server_output(), "File-only logging must enable server output");
        log.progress("file only");
        log.configure_server(true, path);
        log.info("both");
        log.configure_server(false, {});
        log.info("silent");
    } catch (...) {
        std::clog.rdbuf(previous);
        throw;
    }
    std::clog.rdbuf(previous);
    const auto contents = ReadFile(path);
    const auto console = output.str();
    Check(console.find("[OK]") == std::string::npos && console.find("HEALTHY ██▄▀\n") != std::string::npos &&
              console.find('\x1b') == std::string::npos,
          "Redirected console logs preserve UTF-8 without terminal color codes");
    Check(console.find("[INFO] [+") == 0 && console.find("hidden") == std::string::npos &&
              console.find(" ms] startup\n") != std::string::npos && console.find(" ms] ready\n") != std::string::npos &&
              console.find("[WARN] [+") != std::string::npos && console.find("[ERROR] [+") != std::string::npos,
          "Console log levels and elapsed time");
    Check(contents.find("file only\n") != std::string::npos && contents.find("both\n") != std::string::npos &&
              console.find("file only") == std::string::npos && console.find("both\n") != std::string::npos,
          "Server logs should append to the file and optionally mirror to the console");
    Check(!log.has_server_output() && contents.find("silent") == std::string::npos &&
              console.find("silent") == std::string::npos,
          "Disabling both outputs must silence the server");
    std::filesystem::remove(path);
}

void TestDefaultLogger() {
    const std::filesystem::path original = std::filesystem::current_path();
    const std::filesystem::path directory = original / "logger_test_output";
    std::filesystem::create_directory(directory);
    std::filesystem::current_path(directory);
    try {
        mtensor::Logger default_logger;
        default_logger.info("default logger");
    } catch (...) {
        std::filesystem::current_path(original);
        throw;
    }
    std::filesystem::current_path(original);
    Check(ReadFile(directory / ".log") == "[INFO] default logger\n",
          "Default logger must write to .log in the working directory");
    std::filesystem::remove(directory / ".log");
    std::filesystem::remove(directory);
}

}  // namespace

int main() {
    try {
        TestSeparateFiles();
        TestInvalidPath();
        TestDefaultLogger();
        TestServerOutputs();
        std::cout << "Logger tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
