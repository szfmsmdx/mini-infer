#pragma once

#include <nlohmann/json_fwd.hpp>

#include "mini_infer/io/checkpoint.h"

namespace mtensor {

std::unique_ptr<Tokenizer> ReadLegacyTokenizer(const nlohmann::json& checkpoint);
Checkpoint LoadLegacyCheckpoint(const std::filesystem::path& path, Device device);

} // namespace mtensor
