#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <safetensors.hh>

#include "mini_infer/nn/models/model.h"
#include "core/runtime/cpu_affinity.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/nn/modules/linear.h"
#include "ops/matmul/linear_weight.h"

namespace mtensor {
namespace {

namespace st = safetensors;

// 只有 Linear 自己登记的 weight 才能按打包布局解释，不能凭维数判断普通参数。
const Linear* LinearForWeight(const Module& module, const Tensor& parameter) {
    const auto* linear = dynamic_cast<const Linear*>(&module);
    return linear && &linear->weight() == &parameter ? linear : nullptr;
}

st::dtype FileDtype(Dtype type) {
    switch (type) {
    case Dtype::kFloat32:
        return st::kFLOAT32;
    case Dtype::kFloat16:
        return st::kFLOAT16;
    case Dtype::kBFloat16:
        return st::kBFLOAT16;
    case Dtype::kInt8:
        return st::kINT8;
    case Dtype::kUInt8:
        return st::kUINT8;
    case Dtype::kInt16:
        return st::kINT16;
    case Dtype::kInt32:
        return st::kINT32;
    case Dtype::kInt64:
        return st::kINT64;
    }
    throw std::invalid_argument("Unsupported weight dtype");
}

} // namespace

void Model::load_weights(const std::filesystem::path& path, const LoadConfig& load_config) {
    st::safetensors_t file;
    std::string error;
    if (!st::mmap_from_file(path.string(), &file, nullptr, &error)) {
        throw std::runtime_error("Cannot read " + path.string() + ": " + error);
    }

    struct WeightEntry {
        std::array<std::size_t, 2> offsets;
        Tensor parameter;
        bool was_packed;
        bool try_pack;
    };
    std::vector<WeightEntry> weights;
    weights.reserve(file.tensors.size());
    visit_named_parameters([&](const std::string& name, const Tensor& parameter, const Module& module) {
        st::tensor_t tensor;
        if (!file.tensors.at(name, &tensor)) throw std::runtime_error("Missing weight: " + name);
        const auto* linear = LinearForWeight(module, parameter);
        const bool was_packed = linear && parameter.dim() != 2;
        const auto matches_shape = [&](const auto& shape) {
            return std::equal(shape.begin(), shape.end(), tensor.shape.begin(), tensor.shape.end());
        };
        // 只读逻辑形状。整份文件校验通过前，不能解包或改写原模型。
        const bool same_shape = linear ? matches_shape(LinearWeightShape(parameter)) : matches_shape(parameter.shape());
        if (tensor.dtype != FileDtype(parameter.dtype()) || !same_shape) {
            throw std::runtime_error("Weight shape or dtype mismatch: " + name);
        }
        const auto [begin, end] = tensor.data_offsets;
        if (end > file.databuffer_size || begin > end || end - begin != parameter.nbytes()) {
            throw std::runtime_error("Invalid weight offsets: " + name);
        }
        const bool try_pack = load_config.weight_packing && linear && !linear->has_bias() &&
                              supports_packed_weight(*linear) && IsPackableLinearLayout(parameter);
        weights.push_back({tensor.data_offsets, parameter, was_packed, try_pack});
    });
    if (file.tensors.size() != weights.size()) throw std::runtime_error("Weight count differs from model");
    // 先按文件偏移校验整份权重，避免坏文件把已有模型改到一半。
    std::sort(weights.begin(), weights.end(), [](const auto& a, const auto& b) { return a.offsets < b.offsets; });
    std::size_t offset = 0;
    for (const auto& weight : weights) {
        const auto [begin, end] = weight.offsets;
        if (begin != offset) throw std::runtime_error("Overlapping or missing weight data");
        offset = end;
    }
    if (offset != file.databuffer_size) throw std::runtime_error("Unexpected trailing weight data");

    NoGradGuard no_grad;
    const bool needs_cpu_affinity = !ScopedEnvironment::is_active(Device::kCPU);
    std::optional<ScopedCpuAffinity> cpu_affinity;
    for (auto& [range, parameter, was_packed, try_pack] : weights) {
        const auto* source = file.databuffer_addr + range[0];
        if (try_pack) {
            if (needs_cpu_affinity && !cpu_affinity) cpu_affinity.emplace();
            if (TryPackLinearWeight(source, parameter)) continue;
        }
        if (was_packed) {
            ReloadPlainLinearWeight(source, parameter);
        } else if (parameter.is_contiguous()) {
            parameter.update_version();
            CopyBytes(parameter.data_ptr(), parameter.device(), source, Device::kCPU, parameter.nbytes());
        } else {
            parameter.copy_(Tensor(source, parameter.shape(), parameter.dtype(), parameter.device()));
        }
    }
}

void Model::save_weights(const std::filesystem::path& path) const {
    st::safetensors_t file;
    file.metadata.insert("format", "pt");
    visit_named_parameters([&](const std::string& name, const Tensor& parameter, const Module& module) {
        const auto weight = LinearForWeight(module, parameter) ? UnpackLinearWeight(parameter) : parameter;
        const Tensor host = weight.to(Device::kCPU).contiguous();
        const auto* data = static_cast<const std::uint8_t*>(host.data_ptr());
        const auto begin = file.storage.size();
        file.storage.insert(file.storage.end(), data, data + host.nbytes());
        const auto shape = host.shape();
        file.tensors.insert(name, st::tensor_t{FileDtype(host.dtype()), {shape.begin(), shape.end()}, {begin, file.storage.size()}});
    });
    std::string error;
    if (!st::save_to_file(file, path.string(), nullptr, &error)) {
        throw std::runtime_error("Cannot write " + path.string() + ": " + error);
    }
}

} // namespace mtensor
