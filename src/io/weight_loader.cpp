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
#include "mini_infer/nn/modules/linear.h"
#include "ops/matmul/linear_weight.h"

namespace mtensor {
namespace {

namespace st = safetensors;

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
    const auto should_pack = [&](const Module& module, const Tensor& parameter) {
        if (!load_config.weight_packing || !can_pack_linear_weight(parameter)) return false;
        const auto* linear = dynamic_cast<const Linear*>(&module);
        return linear && &parameter == &linear->weight() && !linear->has_bias() && supports_packed_weight(*linear);
    };

    // 加载时不再注册参数，登记表中各 Tensor 的地址稳定。
    struct WeightEntry {
        std::array<std::size_t, 2> offsets;
        Tensor* target;
        bool try_pack;
    };
    std::vector<WeightEntry> weights;
    weights.reserve(file.tensors.size());
    visit_parameter_slots([&](const std::string& name, Tensor& parameter, const Module& module) {
        st::tensor_t tensor;
        if (!file.tensors.at(name, &tensor)) throw std::runtime_error("Missing weight: " + name);
        const auto shape = parameter.shape();
        if (tensor.dtype != FileDtype(parameter.dtype()) ||
            !std::equal(shape.begin(), shape.end(), tensor.shape.begin(), tensor.shape.end())) {
            throw std::runtime_error("Weight shape or dtype mismatch: " + name);
        }
        const auto [begin, end] = tensor.data_offsets;
        if (end > file.databuffer_size || begin > end || end - begin != parameter.nbytes()) {
            throw std::runtime_error("Invalid weight offsets: " + name);
        }
        weights.push_back({tensor.data_offsets, &parameter, should_pack(module, parameter)});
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
    std::optional<ScopedCpuAffinity> affinity;
    for (const auto& [range, target, try_pack] : weights) {
        auto& parameter = *target;
        const auto* source = file.databuffer_addr + range[0];
        if (try_pack) {
            if (!affinity) affinity.emplace();
            if (try_pack_linear_weight(source, parameter)) continue;
        }
        if (parameter.is_contiguous()) {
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
    visit_unpacked_parameters([&](const std::string& name, const Tensor& parameter) {
        const Tensor host = parameter.to(Device::kCPU).contiguous();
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
