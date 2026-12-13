#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

inline std::filesystem::path ConfigPath(int argc, char** argv) {
    if (argc == 1) return "examples/gpt.yaml";
    if (argc != 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        throw std::invalid_argument(std::string("Usage: ") + argv[0] + " [--config <config.yaml>]");
    }
    return argv[2];
}
