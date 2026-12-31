#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/nn/modules/embedding.h"
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/nn/modules/rmsnorm.h"
#include "mini_infer/nn/modules/weight_init.h"

namespace {
using namespace mtensor;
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

static_assert(!std::is_constructible_v<Linear, int, int, const char*>);

void CheckRange(const Tensor& weight, float low, float high) {
    const auto* data = static_cast<const float*>(weight.data_ptr());
    for (std::size_t i = 0; i < weight.numel(); ++i) {
        if (!(low <= data[i] && data[i] <= high)) throw std::runtime_error("initializer range");
    }
}

void CheckEnvironmentSeed() {
    Linear reference(8, 4, false);
    Linear actual(8, 4, false);
    const std::vector<ModuleWeightInit> init{{"", WeightInitKind::kUniform}};
    reference.initialize_weights(init, 42);
    {
        ScopedEnvironment init_env(Device::kCPU, RuntimeConfig{42, 1});
        actual.initialize_weights(init);
        const auto* expected = static_cast<const float*>(reference.weight().data_ptr());
        const auto* values = static_cast<const float*>(actual.weight().data_ptr());
        if (!std::equal(expected, expected + reference.weight().numel(), values)) {
            throw std::runtime_error("weight initialization ignored the runtime seed");
        }
    }
    if (ScopedEnvironment::default_seed() != 1337) throw std::runtime_error("runtime seed was not restored");
}

void CheckInitializers() {
    Linear linear(32, 16);
    Embedding table(16, 32);
    RMSNorm scale(16, 1e-5f);
    const auto parameters = linear.parameters();
    if (parameters[0].version() || parameters[1].version() || table.weight().version() ||
        scale.parameters().front().version()) {
        throw std::runtime_error("construction must not write parameters");
    }
    linear.initialize_weights({{"", WeightInitKind::kUniform}});
    CheckRange(parameters[0], 0.0f, 1.0f);
    CheckRange(parameters[1], 0.0f, 0.0f);
    table.initialize_weights({{"", WeightInitKind::kKaimingUniform}});
    const float bound = std::sqrt(6.0f / 32);
    CheckRange(table.weight(), -bound, bound);
    const float finite = std::numeric_limits<float>::max();
    table.initialize_weights({{"", WeightInitKind::kNormal}});
    CheckRange(table.weight(), -finite, finite);
    linear.initialize_weights({{"", WeightInitKind::kKaimingNormal}});
    CheckRange(linear.weight(), -finite, finite);
    scale.initialize_weights({{"", WeightInitKind::kOnes}});
    CheckRange(scale.parameters()[0], 1.0f, 1.0f);
    scale.initialize_weights({{"", WeightInitKind::kUniform}});
    CheckRange(scale.parameters()[0], 0.0f, 1.0f);
}

struct Group : Module {
    using Module::register_module;
};

void CheckPathRules() {
    Group model;
    const auto attn = model.register_module("attn", std::make_shared<Group>());
    const auto q = attn->register_module("q_proj", std::make_shared<Linear>(8, 4, false));
    const auto k = attn->register_module("k_proj", std::make_shared<Linear>(8, 4, false));
    const auto v = attn->register_module("v_proj", std::make_shared<Linear>(8, 4, false));
    const auto other = model.register_module("attn_extra", std::make_shared<Linear>(8, 4, false));
    model.register_module("shared_q", q);
    const auto weight = q->weight();
    const std::vector<ModuleWeightInit> initializers{
        {"attn.q_proj", WeightInitKind::kKaimingUniform},
        {"", WeightInitKind::kOnes},
        {"attn", WeightInitKind::kZeros},
    };
    model.initialize_weights(initializers, 42);
    std::array<float, 32> expected;
    std::mt19937 rng(42);
    kaiming_uniform_(expected.data(), Dtype::kFloat32, rng, 8, 4);
    if (weight.version() != 1 || !weight.shares_storage(q->weight()) ||
        !std::equal(expected.begin(), expected.end(), static_cast<const float*>(weight.data_ptr()))) {
        throw std::runtime_error("shared Q must use the most specific rule exactly once");
    }
    CheckRange(k->weight(), 0, 0);
    CheckRange(v->weight(), 0, 0);
    CheckRange(other->weight(), 1, 1);

    model.initialize_weights({
        {"", WeightInitKind::kZeros},
        {"attn", WeightInitKind::kNone},
        {"attn.k_proj", WeightInitKind::kOnes},
    });
    CheckRange(other->weight(), 0, 0);
    model.initialize_weights({{"attn.v_proj", WeightInitKind::kOnes}});
    if (weight.version() != 1 || other->weight().version() != 2 || v->weight().version() != 2) {
        throw std::runtime_error("unmatched or skipped weights changed");
    }
    CheckRange(k->weight(), 1, 1);
    CheckRange(v->weight(), 1, 1);
}

void CheckInvalidRules() {
    Group model;
    const auto projection = model.register_module("proj", std::make_shared<Linear>(4, 8));
    model.register_module("norm", std::make_shared<RMSNorm>(8, 1e-5f));
    const auto reject = [&](const std::vector<ModuleWeightInit>& initializers) {
        try {
            model.initialize_weights(initializers);
        } catch (const std::invalid_argument&) {
            if (projection->weight().version() != 0) throw std::runtime_error("invalid rules changed weights");
            return;
        }
        throw std::runtime_error("invalid initialization rule accepted");
    };
    reject({{"", WeightInitKind::kNormal}, {"proj.weight", WeightInitKind::kUniform}});
    reject({{"proj", WeightInitKind::kNormal}, {"proj", WeightInitKind::kZeros}});
    reject({{"", WeightInitKind::kKaimingNormal}});
    reject({{"proj", WeightInitFn{}}});
}

} // namespace

int main() {
    try {
        CheckKaimingUniform();
        CheckKaimingNormal();
        CheckEnvironmentSeed();
        CheckInitializers();
        CheckPathRules();
        CheckInvalidRules();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
