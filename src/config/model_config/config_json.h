#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace mtensor {

// eos_token_id 可以是单个整数或数组；没有声明结束符时返回空列表。
inline std::vector<std::int32_t> ReadEosTokenIds(const nlohmann::json& fields, int vocab_size) {
    const auto it = fields.find("eos_token_id");
    if (it == fields.end() || it->is_null()) return {};
    if (!it->is_number_integer() && !it->is_array()) {
        throw std::invalid_argument("eos_token_id must be an integer or an array of integers");
    }
    std::vector<std::int32_t> ids;
    // nlohmann::json 对标量迭代一次，对数组逐项迭代。
    for (const auto& id : *it) {
        if (!id.is_number_integer() || id < 0 || id >= vocab_size) {
            throw std::invalid_argument("Invalid eos_token_id for the model vocabulary");
        }
        ids.push_back(id.get<std::int32_t>());
    }
    return ids;
}

inline void WriteEosTokenIds(nlohmann::json& fields, const std::vector<std::int32_t>& ids) {
    if (ids.size() == 1)
        fields["eos_token_id"] = ids.front();
    else if (!ids.empty())
        fields["eos_token_id"] = ids;
}

inline int ReadDimension(const nlohmann::json& fields, const char* name) {
    const auto& value = fields.at(name);
    if (!value.is_number_integer() || value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string("Invalid model dimension: ") + name);
    }
    return value.get<int>();
}

} // namespace mtensor
