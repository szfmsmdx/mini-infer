#pragma once

#include <filesystem>
#include <yaml-cpp/yaml.h>

namespace mtensor {

YAML::Node ReadYamlConfig(const std::filesystem::path& path);
YAML::Node GetNode(const YAML::Node& parent, const char* key);

} // namespace mtensor
