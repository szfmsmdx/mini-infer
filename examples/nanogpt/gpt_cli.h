#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <nlohmann/json.hpp>

#include "mini_infer/tensor/device.h"

inline std::filesystem::path ConfigPath(int argc, char** argv) {
    if (argc == 1) return "examples/gpt2.json";
    if (argc != 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        throw std::invalid_argument(std::string("Usage: ") + argv[0] + " [--config <config.json>]");
    }
    return argv[2];
}

inline nlohmann::json ReadConfig(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open config: " + path.string());
    return nlohmann::json::parse(input);
}

inline std::filesystem::path ReadPath(const nlohmann::json& node, const char* key,
                                      const std::filesystem::path& config_path) {
    namespace fs = std::filesystem;
    const auto value = node.at(key).get<std::string>();
    if (value.empty()) {
        throw std::invalid_argument(std::string(key) + " must be a nonempty path");
    }
    return (fs::absolute(config_path).parent_path() / fs::u8path(value)).lexically_normal();
}

inline mtensor::Device ReadDevice(const nlohmann::json& node) {
    const auto name = node.at("device").get<std::string>();
    if (name == "cpu") return mtensor::Device::kCPU;
#ifdef ENABLE_CUDA
    if (name == "cuda" || name == "auto") return mtensor::Device::kCUDA;
#else
    if (name == "auto") return mtensor::Device::kCPU;
    if (name == "cuda") throw std::invalid_argument("model.device requires a CUDA build");
#endif
    throw std::invalid_argument("model.device must be auto, cpu or cuda");
}
