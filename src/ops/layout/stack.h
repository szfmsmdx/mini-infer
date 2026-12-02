#pragma once

#include <vector>

#include "mini_infer/tensor/tensor.h"

namespace mtensor {

Tensor Stack(std::vector<Tensor> inputs);

} // namespace mtensor
