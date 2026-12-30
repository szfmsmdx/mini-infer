#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef LINEAR_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/core/autograd/autograd.h"

namespace {
using namespace mtensor;

#ifdef LINEAR_TEST_CUDA
constexpr Device kDevice = Device::kCUDA;
#else
constexpr Device kDevice = Device::kCPU;
#endif

void Check(const Tensor& tensor, const std::vector<int>& shape,
           const std::vector<float>& values, const char* name, Dtype dtype = Dtype::kFloat32) {
    if (tensor.shape() != shape || tensor.dtype() != dtype ||
        tensor.device() != kDevice || tensor.numel() != values.size()) {
        throw std::runtime_error(name);
    }
    const Tensor host = tensor.contiguous().to(Device::kCPU).to(Dtype::kFloat32);
    if (!std::equal(values.begin(), values.end(), static_cast<const float*>(host.data_ptr()))) {
        throw std::runtime_error(name);
    }
}

void CheckLinear(bool with_bias) {
    const float x_data[] = {1, 2, 3, 4, 5, 6};
    const float w_data[] = {1, 0, 2, 2, 1, -1};
    const float b_data[] = {10, -2};
    const float g_data[] = {2, 3, 5, 7};
    Tensor x(x_data, {2, 3}, Dtype::kFloat32, kDevice);
    Tensor w(w_data, {2, 3}, Dtype::kFloat32, kDevice);
    Tensor b(b_data, {2}, Dtype::kFloat32, kDevice);
    const Tensor g(g_data, {2, 2}, Dtype::kFloat32, kDevice);
    x.requires_grad_(true);

    Linear affine = with_bias ? Linear(w, b) : Linear(w);
    Module& module = affine;
    const auto parameters = module.parameters();
    if (parameters.size() != (with_bias ? 2u : 1u) ||
        parameters[0].data_ptr() != w.data_ptr() || parameters[0].requires_grad() ||
        (with_bias && (parameters[1].data_ptr() != b.data_ptr() || parameters[1].requires_grad()))) {
        throw std::runtime_error("Linear must register injected parameters without changing them");
    }
    w.requires_grad_(true);
    b.requires_grad_(true);

    Tensor y = module(x);
    if (with_bias) Check(y, {2, 2}, {17, -1, 26, 5}, "linear with bias");
    else Check(y, {2, 2}, {7, 1, 16, 7}, "linear without bias");
    y.backward(g);
    Check(x.grad(), {2, 3}, {8, 3, 1, 19, 7, 3}, "linear input gradient");
    Check(w.grad(), {2, 3}, {22, 29, 36, 31, 41, 51}, "linear weight gradient");
    if (with_bias) Check(b.grad(), {2}, {7, 10}, "linear bias gradient");
}

void CheckLinearOut() {
    Linear projection(full({2, 3}, 1.0f, Dtype::kFloat32, kDevice));
    const auto x = full({2, 3}, 2.0f, Dtype::kFloat32, kDevice);
    auto storage = full({3, 2}, -1.0f, Dtype::kFloat32, kDevice);
    auto out = storage.narrow(0, 0, 2);
    const auto version = storage.version();
    const auto expect_rejection = [&](Linear& layer) {
        try {
            layer.forward_out(x, out);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Linear::forward_out accepted gradients or bias");
    };
    expect_rejection(projection);
    NoGradGuard no_grad;
    Linear biased(projection.weight(), full({2}, 1.0f, Dtype::kFloat32, kDevice));
    expect_rejection(biased);
    if (&projection.forward_out(x, out) != &out || storage.version() != version + 1) {
        throw std::runtime_error("Linear::forward_out must write the supplied view exactly once");
    }
    Check(storage, {3, 2}, {6, 6, 6, 6, -1, -1}, "Linear::forward_out active rows");
}

void CheckSizedLinear(bool with_bias, int in_features, int out_features, Dtype dtype) {
    Linear layer(in_features, out_features, with_bias, kDevice, dtype);
    layer.initialize_weights({{"", WeightInitKind::kKaimingUniform}});
    auto parameters = layer.parameters();
    if (parameters.size() != (with_bias ? 2u : 1u) ||
        !std::all_of(parameters.begin(), parameters.end(), [](const Tensor& parameter) {
            return parameter.requires_grad();
        })) {
        throw std::runtime_error("Linear must register its trainable parameters");
    }
    if (with_bias) {
        Check(parameters[1], {out_features}, std::vector<float>(out_features, 0.0f),
              "Linear initialization must zero bias", dtype);
        parameters[1].fill_(3.0f);
    }
    parameters[0].fill_(1.0f);

    const Tensor x = full({1, in_features}, 2.0f, dtype, kDevice);
    Tensor y = layer(x);
    const float expected = 2.0f * in_features + (with_bias ? 3.0f : 0.0f);
    Check(y, {1, out_features}, std::vector<float>(out_features, expected),
          "Linear forward must use the registered parameters", dtype);
    y.sum().backward();
    Check(parameters[0].grad(), {out_features, in_features},
          std::vector<float>(out_features * in_features, 2.0f), "registered Linear weight gradient", dtype);
    if (with_bias) {
        Check(parameters[1].grad(), {out_features}, std::vector<float>(out_features, 1.0f),
              "registered Linear bias gradient", dtype);
    }
}

void CheckInvalidParameters() {
    struct Case {
        std::vector<int> weight_shape, bias_shape;
        const char* name;
    };
    std::string accepted;
    for (const Case& c : {Case{{3}, {2}, "rank-1 weight"},
                          Case{{2, 3}, {2, 1}, "rank-2 bias"},
                          Case{{2, 3}, {1}, "bias length 1 instead of 2"}}) {
        const Tensor weight(c.weight_shape, Dtype::kFloat32, kDevice);
        const Tensor bias(c.bias_shape, Dtype::kFloat32, kDevice);
        try {
            Linear layer(weight, bias);
        } catch (const std::invalid_argument&) {
            continue;
        }
        if (!accepted.empty()) accepted += ", ";
        accepted += c.name;
    }
    if (!accepted.empty()) throw std::runtime_error("Linear constructor accepted: " + accepted);
}
}  // namespace

int main() {
    try {
#ifdef LINEAR_TEST_CUDA
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        CheckLinear(false);
        CheckLinear(true);
        CheckLinearOut();
        for (bool with_bias : {false, true}) {
            CheckSizedLinear(with_bias, 128, 256, Dtype::kFloat32);
            CheckSizedLinear(with_bias, 33, 17, Dtype::kFloat16);
            CheckSizedLinear(with_bias, 33, 17, Dtype::kBFloat16);
        }
        CheckInvalidParameters();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
