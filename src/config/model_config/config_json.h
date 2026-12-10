#pragma once

#include <limits>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

namespace mtensor {

inline int ReadDimension(const nlohmann::json& fields, const char* name) {
    const auto& value = fields.at(name);
    if (!value.is_number_integer() || value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("Invalid model dimension: ") + name);
    }
    return value.get<int>();
}

} // namespace mtensor
