#pragma once

#include <filesystem>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

void SaveWeights(const std::filesystem::path& path, const Model& model);

} // namespace mtensor
