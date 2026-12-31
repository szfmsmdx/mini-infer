#pragma once

#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <variant>

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

class Tensor;

enum class WeightInitKind { kNone,
                            kNormal,
                            kUniform,
                            kKaimingNormal,
                            kKaimingUniform,
                            kOnes,
                            kZeros };

// 回调按 dtype 原地填充连续的 CPU Tensor，只在 initialize_weights 期间调用。
using WeightInitFn = std::function<void(Tensor&)>;

struct ModuleWeightInit {
    // 相对于调用 initialize_weights 的模块，按注册名用点分隔，不含参数名。
    std::string module_path;
    std::variant<WeightInitKind, WeightInitFn> initializer;
};

namespace weight_init {

// values 指向按 dtype 分配的连续主机缓冲区。
void normal_(void* values, Dtype dtype, std::size_t count, std::mt19937& rng,
             float mean = 0.0f, float stddev = 1.0f);
void uniform_(void* values, Dtype dtype, std::size_t count, std::mt19937& rng,
              float low = 0.0f, float high = 1.0f);

enum class FanMode { kFanIn, kFanOut };

// 权重形状为 [fan_out, fan_in]；a 是 Leaky ReLU 负半轴斜率，a=0 即 ReLU。
void kaiming_uniform_(void* values, Dtype dtype, std::mt19937& rng, int fan_in, int fan_out,
                      double a = 0.0, FanMode mode = FanMode::kFanIn);
void kaiming_normal_(void* values, Dtype dtype, std::mt19937& rng, int fan_in, int fan_out,
                     double a = 0.0, FanMode mode = FanMode::kFanIn);

// 调用方持有 rng，须保证它在初始化期间有效。
WeightInitFn make_normal_initializer(std::mt19937& rng, float stddev);

} // namespace weight_init
} // namespace mtensor
