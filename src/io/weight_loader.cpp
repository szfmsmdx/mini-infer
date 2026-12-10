#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <safetensors.hh>

#include "io/weight_loader.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"

namespace mtensor {
namespace {

namespace st = safetensors;

st::dtype FileDtype(Dtype type) {
    switch (type) {
        case Dtype::kFloat32: return st::kFLOAT32;
        case Dtype::kFloat16: return st::kFLOAT16;
        case Dtype::kBFloat16: return st::kBFLOAT16;
        case Dtype::kInt8: return st::kINT8;
        case Dtype::kUInt8: return st::kUINT8;
        case Dtype::kInt16: return st::kINT16;
        case Dtype::kInt32: return st::kINT32;
        case Dtype::kInt64: return st::kINT64;
    }
    throw std::invalid_argument("Unsupported weight dtype");
}

} // namespace

void Model::load_weights(const std::filesystem::path& path) {
    st::safetensors_t file;
    std::string error;
    if (!st::mmap_from_file(path.string(), &file, nullptr, &error)) {
        throw std::runtime_error("Cannot read " + path.string() + ": " + error);
    }
    const auto parameters = named_parameters();
    if (file.tensors.size() != parameters.size()) throw std::runtime_error("Weight count differs from model");
    std::vector<std::pair<std::array<std::size_t, 2>, Tensor>> weights;
    for (const auto& [name, parameter] : parameters) {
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
        weights.emplace_back(tensor.data_offsets, parameter);
    }
    // 先按文件偏移校验整份权重，避免坏文件把已有模型改到一半。
    std::sort(weights.begin(), weights.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::size_t offset = 0;
    for (const auto& weight : weights) {
        const auto [begin, end] = weight.first;
        if (begin != offset) throw std::runtime_error("Overlapping or missing weight data");
        offset = end;
    }
    if (offset != file.databuffer_size) throw std::runtime_error("Unexpected trailing weight data");

    NoGradGuard no_grad;
    for (auto& [range, parameter] : weights) {
        const auto* data = file.databuffer_addr + range[0];
        if (parameter.is_contiguous()) {
            parameter.update_version();
            CopyBytes(parameter.data_ptr(), parameter.device(), data, Device::kCPU, parameter.nbytes());
        } else {
            parameter.copy_(Tensor(data, parameter.shape(), parameter.dtype(), parameter.device()));
        }
    }
}

void SaveWeights(const std::filesystem::path& path, const Model& model) {
    st::safetensors_t file;
    file.metadata.insert("format", "pt");
    for (const auto& [name, parameter] : model.named_parameters()) {
        const Tensor host = parameter.to(Device::kCPU).contiguous();
        const auto* data = static_cast<const std::uint8_t*>(host.data_ptr());
        const auto begin = file.storage.size();
        file.storage.insert(file.storage.end(), data, data + host.nbytes());
        const auto shape = host.shape();
        file.tensors.insert(name, st::tensor_t{FileDtype(host.dtype()), {shape.begin(), shape.end()},
                                               {begin, file.storage.size()}});
    }
    std::string error;
    if (!st::save_to_file(file, path.string(), nullptr, &error)) {
        throw std::runtime_error("Cannot write " + path.string() + ": " + error);
    }
}

} // namespace mtensor
