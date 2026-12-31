#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "mini_infer/nn/modules/weight_init.h"
#include "backend/common/dtype_dispatch.h"
#include "core/runtime/memory.h"
#include "core/tensor/check.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/nn/modules/module.h"

namespace mtensor::weight_init {
namespace {

double kaiming_std(int fan_in, int fan_out, double a, FanMode mode) {
    if (fan_in <= 0 || fan_out <= 0 || !std::isfinite(a)) {
        throw std::invalid_argument("Kaiming initialization requires positive fan dimensions and a finite slope");
    }
    const int fan = mode == FanMode::kFanIn ? fan_in : fan_out;
    const double gain = std::sqrt(2.0) / std::hypot(1.0, a);
    return gain / std::sqrt(static_cast<double>(fan));
}

}  // namespace

void normal_(void* values, Dtype dtype, std::size_t count, std::mt19937& rng, float mean, float stddev) {
    if (!std::isfinite(stddev) || stddev < 0.0f) {
        throw std::invalid_argument("normal_: standard deviation must be finite and nonnegative");
    }
    DispatchFloatingDtypes(dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        auto* out = static_cast<T*>(values);
        if (stddev == 0.0f) {
            std::fill_n(out, count, static_cast<T>(mean));
            return;
        }
        std::normal_distribution<float> normal(mean, stddev);
        for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<T>(normal(rng));
    });
}

void uniform_(void* values, Dtype dtype, std::size_t count, std::mt19937& rng, float low, float high) {
    if (!(low <= high)) {
        throw std::invalid_argument("uniform_: low must not exceed high");
    }
    std::uniform_real_distribution<float> uniform(low, high);
    DispatchFloatingDtypes(dtype, [&](auto tag) {
        using T = typename decltype(tag)::type;
        auto* out = static_cast<T*>(values);
        for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<T>(uniform(rng));
    });
}

void kaiming_uniform_(void* values, Dtype dtype, std::mt19937& rng, int fan_in, int fan_out,
                      double a, FanMode mode) {
    const double stddev = kaiming_std(fan_in, fan_out, a, mode);
    const float bound = static_cast<float>(std::sqrt(3.0) * stddev);
    uniform_(values, dtype, static_cast<std::size_t>(fan_out) * fan_in, rng, -bound, bound);
}

void kaiming_normal_(void* values, Dtype dtype, std::mt19937& rng, int fan_in, int fan_out,
                     double a, FanMode mode) {
    const auto stddev = static_cast<float>(kaiming_std(fan_in, fan_out, a, mode));
    normal_(values, dtype, static_cast<std::size_t>(fan_out) * fan_in, rng, 0.0f, stddev);
}

WeightInitFn make_normal_initializer(std::mt19937& rng, float stddev) {
    return [&rng, stddev](Tensor& values) {
        normal_(values.data_ptr(), values.dtype(), values.numel(), rng, 0.0f, stddev);
    };
}

}  // namespace mtensor::weight_init

namespace mtensor {
namespace {

void InitializeParameter(Tensor& parameter, const ModuleWeightInit& module_init, std::mt19937& rng) {
    if (const auto* callback = std::get_if<WeightInitFn>(&module_init.initializer)) {
        // 回调只接触临时主机 Tensor，copy_ 会校验回调返回的形状和精度。
        Tensor values(parameter.shape(), parameter.dtype());
        (*callback)(values);
        parameter.copy_(values.to(parameter.device()));
        return;
    }
    const auto kind = std::get<WeightInitKind>(module_init.initializer);
    if (kind == WeightInitKind::kZeros || kind == WeightInitKind::kOnes) {
        parameter.fill_(kind == WeightInitKind::kOnes ? 1.0f : 0.0f);
        return;
    }

    // 内置分布直接写连续 CPU 参数，其他布局或设备逐个参数中转。
    const bool direct = parameter.device() == Device::kCPU && parameter.is_contiguous();
    Tensor values = direct ? parameter : Tensor(parameter.shape(), parameter.dtype());
    if (direct) parameter.update_version();
    if (kind == WeightInitKind::kNormal) {
        weight_init::normal_(values.data_ptr(), values.dtype(), values.numel(), rng);
    } else if (kind == WeightInitKind::kUniform) {
        weight_init::uniform_(values.data_ptr(), values.dtype(), values.numel(), rng);
    } else if (kind == WeightInitKind::kKaimingNormal) {
        weight_init::kaiming_normal_(values.data_ptr(), values.dtype(), rng, values.size(1), values.size(0));
    } else if (kind == WeightInitKind::kKaimingUniform) {
        weight_init::kaiming_uniform_(values.data_ptr(), values.dtype(), rng, values.size(1), values.size(0));
    } else {
        throw std::invalid_argument("Unknown weight initializer");
    }
    if (direct) return;
    if (parameter.is_contiguous()) {
        parameter.update_version();
        CopyBytes(parameter.data_ptr(), parameter.device(), values.data_ptr(), Device::kCPU, parameter.nbytes());
    } else {
        parameter.copy_(values.to(parameter.device()));
    }
}

} // namespace

void Module::initialize_weights(const std::vector<ModuleWeightInit>& initializers, std::uint32_t seed) {
    if (initializers.empty()) return;
    std::unordered_map<std::string_view, const ModuleWeightInit*> unmatched;
    for (const auto& module_init : initializers) {
        if (!unmatched.emplace(module_init.module_path, &module_init).second) {
            throw std::invalid_argument("Duplicate initialization path: " + module_init.module_path);
        }
        const auto* callback = std::get_if<WeightInitFn>(&module_init.initializer);
        if (callback && !*callback) throw std::invalid_argument("Empty initializer: " + module_init.module_path);
    }

    // 先解析整棵树，路径或形状错误时不写入任何参数。
    const ModuleWeightInit zero_bias{"", WeightInitKind::kZeros};
    std::vector<std::pair<Tensor, const ModuleWeightInit*>> pending;
    std::vector<const ModuleWeightInit*> ancestors;
    visit_named_modules([&](const Module& module, std::string_view module_path, std::size_t depth) {
        ancestors.resize(depth);
        const ModuleWeightInit* module_init = ancestors.empty() ? nullptr : ancestors.back();
        const auto it = unmatched.find(module_path);
        if (it != unmatched.end()) {
            module_init = it->second;
            unmatched.erase(it);
        }
        ancestors.push_back(module_init);
        if (!module_init) return;
        const auto* kind = std::get_if<WeightInitKind>(&module_init->initializer);
        if (kind && *kind == WeightInitKind::kNone) return;
        const bool kaiming = kind && (*kind == WeightInitKind::kKaimingUniform || *kind == WeightInitKind::kKaimingNormal);
        for (const auto& entry : module.parameters_) {
            const auto& name = entry.name;
            const auto& parameter = entry.tensor;
            CheckNotEmpty(parameter, "Cannot initialize an empty parameter");
            CheckBroadcastWritable(parameter);
            CheckFloatingDtype(parameter.dtype(), "Weight initialization requires floating-point parameters");
            if (kaiming && name != "bias" && parameter.dim() != 2) {
                throw std::invalid_argument("Kaiming initialization requires a matrix: " + entry.full_name(module_path));
            }
            pending.emplace_back(parameter, name == "bias" ? &zero_bias : module_init);
        }
    });
    if (!unmatched.empty()) {
        throw std::invalid_argument("Unknown initialization path: " + unmatched.begin()->second->module_path);
    }

    NoGradGuard no_grad;
    std::mt19937 rng(seed);
    for (auto& [parameter, module_init] : pending) InitializeParameter(parameter, *module_init, rng);
}

} // namespace mtensor
