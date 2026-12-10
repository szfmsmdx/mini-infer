#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/nn/modules/rmsnorm.h"
#include "mini_infer/nn/modules/weight_init.h"

namespace {
using namespace mtensor::weight_init;

void CheckKaimingUniform() {
    constexpr int fan_in = 8;
    constexpr int fan_out = 2;
    std::array<float, fan_in * fan_out> values;
    std::mt19937 actual_rng(42), reference_rng(42);
    kaiming_uniform_(values.data(), mtensor::Dtype::kFloat32, actual_rng, fan_in, fan_out, std::sqrt(5.0));

    const float bound = 1.0f / std::sqrt(static_cast<float>(fan_in));
    std::uniform_real_distribution<float> expected(-bound, bound);
    for (float value : values) {
        if (!(std::abs(value - expected(reference_rng)) <= 1e-6f)) {
            throw std::runtime_error("Kaiming uniform did not use the Linear fan_in bound");
        }
    }
}

void CheckKaimingNormal() {
    constexpr int fan_in = 8;
    constexpr int fan_out = 2;
    std::array<float, fan_in * fan_out> values;
    std::mt19937 actual_rng(42), reference_rng(42);
    kaiming_normal_(values.data(), mtensor::Dtype::kFloat32, actual_rng, fan_in, fan_out, 0.0, FanMode::kFanOut);

    // ReLU 的 gain 是 sqrt(2)，fan_out 为 2 时标准差为 1。
    std::normal_distribution<float> expected(0.0f, 1.0f);
    for (float value : values) {
        if (value != expected(reference_rng)) {
            throw std::runtime_error("Kaiming normal did not use the ReLU fan_out scale");
        }
    }
}

void CheckNamedInitializers() {
    using namespace mtensor;
    const auto check_range = [](const Tensor& weight, float low, float high) {
        const float* data = static_cast<const float*>(weight.data_ptr());
        for (std::size_t i = 0; i < weight.numel(); ++i) {
            if (!(low <= data[i] && data[i] <= high)) throw std::runtime_error("named initializer range");
        }
    };
    const Linear linear(32, 16, "uniform");
    check_range(linear.parameters()[0], 0.0f, 1.0f);
    check_range(linear.parameters()[1], 0.0f, 0.0f);
    const Embedding table(16, 32, std::string("kaiming_uniform"));
    const float bound = std::sqrt(6.0f / 32);
    check_range(table.weight(), -bound, bound);
    const float finite = std::numeric_limits<float>::max();
    check_range(Embedding(8, 16, "normal").weight(), -finite, finite);
    check_range(Linear(16, 8, "kaiming_normal", false).parameters()[0], -finite, finite);
    const RMSNorm default_scale(16, 1e-5f, Device::kCPU, "");
    check_range(default_scale.parameters()[0], 1.0f, 1.0f);
    const RMSNorm random_scale(16, 1e-5f, Device::kCPU, "uniform");
    check_range(random_scale.parameters()[0], 0.0f, 1.0f);
    const auto expect_invalid = [](auto make_layer) {
        try {
            make_layer();
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid initializer accepted");
    };
    expect_invalid([] { Linear invalid(8, 4, "unknown"); });
    expect_invalid([] { RMSNorm scale(8, 1e-5f, Device::kCPU, "kaiming_normal"); });
}

} // namespace

int main() {
    try {
        CheckKaimingUniform();
        CheckKaimingNormal();
        CheckNamedInitializers();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
