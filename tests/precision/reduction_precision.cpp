#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <nlohmann/json.hpp>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "mini_infer/ops/activation.h"

namespace {
using namespace mtensor;
using nlohmann::json;

Tensor Input(const std::vector<int>& shape, unsigned seed, Dtype dtype, Device device) {
    std::size_t count = 1;
    for (int size : shape) count *= size;
    std::mt19937 rng(seed);
    std::vector<float> values(count);
    for (float& value : values) value = (static_cast<int>(rng() % 201) - 100) / 100.0f;
    return Tensor(values.data(), shape, Dtype::kFloat32, device).to(dtype);
}

json Cases(Dtype dtype, Device device) {
    // 复用 compare_torch.decode 的格式，让两份参考都从实际量化后的输入开始。
    const auto sample = [=](const Tensor& tensor) -> json {
        if (tensor.empty() || tensor.dtype() != dtype || tensor.device() != device) {
            throw std::runtime_error("missing tensor or unexpected dtype/device");
        }
        const Tensor host = tensor.detach().contiguous().to(Device::kCPU);
        const auto* bytes = static_cast<const std::byte*>(host.data_ptr());
        const auto width = host.element_size();
        std::vector<std::uint32_t> bits(host.numel());
        for (std::size_t i = 0; i < host.numel(); ++i) {
            std::memcpy(&bits[i], bytes + i * width, width);
        }
        return {{"shape", host.shape().to_vector()}, {"stride", host.stride().to_vector()}, {"offset", 0}, {"bits", bits}};
    };

    const auto matmul_case = [&](int m, int k, int n, bool transpose) -> json {
        Tensor a = Input({m, k}, 1, dtype, device);
        Tensor b = Input({transpose ? n : k, transpose ? k : n}, 2, dtype, device);
        a.requires_grad_(true);
        b.requires_grad_(true);
        Tensor y = a.matmul(transpose ? b.transpose(0, 1) : b);
        const Tensor g = Input({m, n}, 3, dtype, device);
        y.backward(g);
        return {{"a", sample(a)}, {"b", sample(b)}, {"g", sample(g)}, {"forward", sample(y)}, {"grad_a", sample(a.grad())}, {"grad_b", sample(b.grad())}};
    };

    const auto reduction = [&](std::string_view op, int dim) -> json {
        Tensor x = Input({3, 33}, 4, dtype, device);
        x.requires_grad_(true);
        Tensor y;
        if (op == "sum")
            y = dim < 0 ? x.sum() : x.sum(dim);
        else if (op == "mean")
            y = dim < 0 ? x.mean() : x.mean(dim);
        else
            y = softmax(x, dim);
        const Tensor g = Input(y.shape().to_vector(), 5, dtype, device);
        y.backward(g);
        return {{"x", sample(x)}, {"g", sample(g)}, {"forward", sample(y)}, {"backward", sample(x.grad())}};
    };

    return {{"matmul", matmul_case(2, 3, 4, false)}, {"matmul_transpose", matmul_case(5, 33, 7, true)}, {"sum_all", reduction("sum", -1)}, {"sum_last", reduction("sum", 1)}, {"mean_all", reduction("mean", -1)}, {"mean_last", reduction("mean", 1)}, {"softmax_first", reduction("softmax", 0)}, {"softmax_last", reduction("softmax", 1)}};
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc != 3) throw std::invalid_argument("expected output file and device");
        const std::string_view device_name = argv[2];
        Device device = Device::kCPU;
        if (device_name == "cuda") {
#ifdef ENABLE_CUDA
            int count = 0;
            const auto status = cudaGetDeviceCount(&count);
            if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                (status == cudaSuccess && count == 0)) return 77;
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            device = Device::kCUDA;
#else
            return 77;
#endif
        } else if (device_name != "cpu") {
            throw std::invalid_argument("expected cpu or cuda");
        }

        json result{{"device", device_name}};
        for (Dtype dtype : {Dtype::kFloat32, Dtype::kFloat16, Dtype::kBFloat16}) {
            result[dtype_name(dtype)] = Cases(dtype, device);
        }
        std::ofstream output{std::filesystem::path(argv[1])};
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << result << '\n';
        output.close();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
