#pragma once

#include <cstddef>
#include <functional>
#include <random>

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

class Tensor;

// 层分配连续的 CPU Tensor，回调按其 dtype 原地填充初值。
using WeightInitializer = std::function<void(Tensor&)>;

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

// 调用方持有 rng；层在构造期间立即消费初始化器。
WeightInitializer make_normal_initializer(std::mt19937& rng, float stddev);

} // namespace weight_init
} // namespace mtensor
