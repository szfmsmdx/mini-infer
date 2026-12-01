#include <fstream>
#include <stdexcept>
#include <string>

#include "mini_infer/config/config_parser.h"

namespace mtensor {

YAML::Node ReadYamlConfig(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open config: " + path.u8string());
    auto root = YAML::Load(input);
    if (!root.IsMap()) throw std::invalid_argument("YAML config root must be a mapping");
    return root;
}

YAML::Node GetNode(const YAML::Node& parent, const char* key) {
    if (!parent || !parent.IsMap()) {
        throw std::invalid_argument(std::string("Expected a mapping before key: ") + key);
    }
    const auto node = parent[key];
    if (!node || node.IsNull()) throw std::invalid_argument(std::string("Missing required config key: ") + key);
    return node;
}

} // namespace mtensor
