#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef MATMUL_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/ops/matmul.h"
#include "mini_infer/core/autograd/autograd.h"

namespace {
using namespace mtensor;

#ifdef MATMUL_TEST_CUDA
constexpr Device kDevice = Device::kCUDA;
#else
constexpr Device kDevice = Device::kCPU;
#endif

template <typename T>
void CheckInteger(Dtype dtype) {
    const T a[] = {std::numeric_limits<T>::max(), 1};
    const T b[] = {2, 3};
    const Tensor lhs(a, {1, 2}, dtype, kDevice);
    const Tensor rhs(b, {2, 1}, dtype, kDevice);
    const Tensor out = lhs.matmul(rhs);
    if (out.grad_node()) throw std::runtime_error("integer matmul created a grad node");
    const Tensor result = out.to(Device::kCPU);
    if (result.dtype() != dtype || *static_cast<const T*>(result.data_ptr()) != 1) {
        throw std::runtime_error("integer matmul wrapping");
    }
}

template <auto Encode, auto Decode>
void CheckHalf(Dtype dtype) {
    const std::uint16_t a[] = {Encode(256), Encode(0.0625f), Encode(-256)};
    const std::uint16_t b[] = {Encode(1), Encode(1), Encode(1)};
    Tensor lhs(a, {1, 3}, dtype, kDevice);
    const Tensor rhs(b, {3, 1}, dtype, kDevice);
    lhs.requires_grad_(true);
    const Tensor out = lhs.matmul(rhs);
    if (!out.grad_node()) throw std::runtime_error("half matmul missing grad node");
    const Tensor result = out.to(Device::kCPU);
    if (result.dtype() != dtype || Decode(result.data_ptr()) != 0.0625f) {
        throw std::runtime_error("half matmul FP32 accumulation");
    }
}

void CheckHalfTiles(Dtype dtype) {
    // M、K、N 都有尾块。两个输入从非对齐位置开始，A 还要转置。
    constexpr int m = 17, k = 33, n = 19;
    std::vector<float> a(k * (m + 1)), b(k * (n + 1));
    for (int p = 0; p < k; ++p) {
        for (int i = 0; i < m; ++i) a[p * (m + 1) + i + 1] = (p + 2 * i) % 5 - 2;
        for (int j = 0; j < n; ++j) b[p * (n + 1) + j + 1] = (3 * p + j) % 7 - 3;
    }
    const auto lhs = Tensor(a.data(), {k, m + 1}, Dtype::kFloat32, kDevice).to(dtype).narrow(1, 1, m).transpose(0, 1);
    const auto rhs = Tensor(b.data(), {k, n + 1}, Dtype::kFloat32, kDevice).to(dtype).narrow(1, 1, n);
    Tensor storage = full({m + 2, n}, 42.0f, dtype, kDevice);
    Tensor out = storage.narrow(0, 1, m);
    matmul_out(lhs, rhs, out);
    const Tensor host = storage.to(Device::kCPU).to(Dtype::kFloat32);
    const auto* values = static_cast<const float*>(host.data_ptr());
    for (int j = 0; j < n; ++j) {
        if (values[j] != 42 || values[(m + 1) * n + j] != 42) {
            throw std::runtime_error("matmul_out wrote outside the output view");
        }
        for (int i = 0; i < m; ++i) {
            float expected = 0;
            for (int p = 0; p < k; ++p) {
                expected += a[p * (m + 1) + i + 1] * b[p * (n + 1) + j + 1];
            }
            if (values[(i + 1) * n + j] != expected) throw std::runtime_error("strided half matmul");
        }
    }
}

void CheckHalfLongK(Dtype dtype) {
    // 首个 K 块累加到 4096，随后 255 个块各加 1，尾项抵消 4096。
    // 若每 16 项就舍入到 FP16/BF16，后续的 1 都会丢失。
    constexpr int k = 4097, n = 17;
    std::vector<float> row(k, 0.0625f);
    std::fill_n(row.begin(), 16, 256.0f);
    row.back() = -4096.0f;
    const auto a = Tensor(row.data(), {1, k}, Dtype::kFloat32, kDevice).to(dtype).broadcast({2, k});
    const auto b = full({n, k}, 1.0f, dtype, kDevice).transpose(0, 1);
    const Tensor host = a.matmul(b).to(Device::kCPU).to(Dtype::kFloat32);
    const auto* values = static_cast<const float*>(host.data_ptr());
    for (int i = 0; i < 2 * n; ++i) {
        if (values[i] != 255) throw std::runtime_error("long half dot product lost FP32 accumulation or K tail");
    }
}

void CheckBF16Projection(int m, int k, int n, int offset = 0, int padding = 2) {
    // 同时覆盖连续矩阵和带填充的视图；未对齐起点、K 尾部和 N 尾部都不能读到填充值。
    const int stride = k + padding;
    std::vector<float> x(m * stride, 99), w(n * stride, 99);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) x[i * stride + offset + p] = ((i + 2 * p) % 13 - 6) * 0.125f;
    }
    for (int j = 0; j < n; ++j) {
        for (int p = 0; p < k; ++p) w[j * stride + offset + p] = ((3 * j + p) % 11 - 5) * 0.125f;
    }
    const auto input = [&](const std::vector<float>& values, int rows) {
        return Tensor(values.data(), {rows, stride}, Dtype::kFloat32, kDevice).to(Dtype::kBFloat16).narrow(1, offset, k);
    };
    const auto host = input(x, m).matmul(input(w, n).transpose(0, 1)).to(Device::kCPU).to(Dtype::kFloat32);
    const auto* result = static_cast<const float*>(host.data_ptr());
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float expected = 0;
            for (int p = 0; p < k; ++p) expected += x[i * stride + offset + p] * w[j * stride + offset + p];
            if (result[i * n + j] != static_cast<float>(BFloat16(expected))) {
                throw std::runtime_error("BF16 projection changed the dot product or output row order");
            }
        }
    }
}

void CheckTinyBF16CPU() {
    // 回退按整个矩阵决定。检查次正规结果时，两个输入都必须是正规数。
    const auto check = [](std::uint16_t a, std::uint16_t b, std::uint16_t expected, const char* message) {
        const Tensor x(&a, {1, 1}, Dtype::kBFloat16);
        const Tensor y(&b, {1, 1}, Dtype::kBFloat16);
        for (const auto& out : {x.matmul(y), y.matmul(x)}) {
            if (*static_cast<const std::uint16_t*>(out.data_ptr()) != expected) throw std::runtime_error(message);
        }
    };
    check(0x0001u, 0x7f00u, EncodeBFloat16(0.015625f), "BF16 matmul flushed a subnormal input");
    check(0x0080u, 0x3f00u, 0x0040u, "BF16 matmul flushed a subnormal result");
    // 向量化点积也须保留次正规值。
    std::uint16_t x[16] = {0x0001u, 0x0080u};
    std::uint16_t w[2][16] = {{0x7f00u}, {0, 0x3f00u}};
    const Tensor y = Tensor(x, {1, 16}, Dtype::kBFloat16).matmul(
        Tensor(w, {2, 16}, Dtype::kBFloat16).transpose(0, 1));
    const auto* values = static_cast<const std::uint16_t*>(y.data_ptr());
    if (values[0] != EncodeBFloat16(0.015625f) || values[1] != 0x0040u) {
        throw std::runtime_error("BF16 projection flushed a subnormal");
    }
    // 两组 8 项的同一 lane 先相加会溢出，按原顺序求和则正负抵消。
    for (int i = 0; i < 16; ++i) x[i] = i % 2 == 0 ? 0x7f7fu : 0xff7fu;
    const Tensor zero = Tensor(x, {1, 16}, Dtype::kBFloat16).matmul(
        full({1, 16}, 1.0f, Dtype::kBFloat16).transpose(0, 1));
    if (DecodeBFloat16(zero.data_ptr()) != 0) throw std::runtime_error("BF16 projection overflowed during reduction");
}

void CheckFloat() {
    const float a[] = {1, 4, 2, 5, 3, 6};
    const float b[] = {7, 9, 11, 8, 10, 12};
    const Tensor lhs(a, {3, 2}, Dtype::kFloat32, kDevice);
    const Tensor rhs(b, {2, 3}, Dtype::kFloat32, kDevice);
    const Tensor result = matmul(lhs.transpose(0, 1), rhs.transpose(0, 1)).to(Device::kCPU);
    const auto* values = static_cast<const float*>(result.data_ptr());
    if (result.shape() != std::vector<int>{2, 2} || result.dtype() != Dtype::kFloat32 ||
        values[0] != 58 || values[1] != 64 || values[2] != 139 || values[3] != 154) {
        throw std::runtime_error("strided FP32 matmul");
    }
    try {
        lhs.matmul(rhs.transpose(0, 1));
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("matmul accepted mismatched inner dimensions");
}

template <typename T>
void CheckGradient(const char* name, const Tensor& input, const std::vector<float>& expected) {
    const std::string label = std::string(dtype_name(input.dtype())) + " " + name;
    if (!input.has_grad()) throw std::runtime_error(label + ": missing gradient");
    const Tensor grad = input.grad();
    if (grad.shape() != input.shape() || grad.dtype() != input.dtype() ||
        grad.device() != input.device() || grad.numel() != expected.size()) {
        throw std::runtime_error(label + ": incorrect gradient metadata");
    }
    const Tensor host = grad.to(Device::kCPU).contiguous();
    const auto* data = static_cast<const T*>(host.data_ptr());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float value = static_cast<float>(data[i]);
        if (value != expected[i]) {
            throw std::runtime_error(label + "[" + std::to_string(i) + "]: expected " +
                                     std::to_string(expected[i]) + ", got " + std::to_string(value));
        }
    }
}

void CheckBackward() {
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {1, 2, 0, 1, 2, -1};
    const float g[] = {2, 3, 5, 7};
    Tensor lhs(a, {2, 3}, Dtype::kFloat32, kDevice);
    Tensor rhs(b, {3, 2}, Dtype::kFloat32, kDevice);
    const Tensor upstream(g, {2, 2}, Dtype::kFloat32, kDevice);
    lhs.requires_grad_(true);
    rhs.requires_grad_(true);
    Tensor out = lhs.matmul(rhs);
    out.backward(upstream);

    CheckGradient<float>("dA", lhs, {8, 3, 1, 19, 7, 3});
    CheckGradient<float>("dB", rhs, {22, 31, 29, 41, 36, 51});

    for (Tensor* input : {&lhs, &rhs}) {
        out = lhs.matmul(rhs);
        input->transpose(0, 1).zero_();
        try {
            out.backward(upstream);
        } catch (const std::logic_error& err) {
            if (std::string(err.what()).find("modified after forward") == std::string::npos) throw;
            continue;
        }
        throw std::runtime_error("matmul backward accepted a modified input");
    }
    NogradNode guard;
    if (lhs.matmul(rhs).grad_node()) throw std::runtime_error("matmul ignored no-grad guard");
}

template <typename T>
void CheckLinearBackward(Dtype dtype) {
    const auto tensor = [dtype](const std::vector<int>& shape, std::initializer_list<float> values) {
        const std::vector<T> stored(values.begin(), values.end());
        return Tensor(stored.data(), shape, dtype, kDevice);
    };
    Tensor x = tensor({2, 3}, {1, -2, 0.5f, 3, 1, -1});
    Tensor w = tensor({4, 3}, {1, 0.5f, -1, -2, 1, 0, 0.5f, 3, 2, 1, -1, 0.5f});
    const Tensor g = tensor({2, 4}, {0.5f, -1, 2, 3, -2, 1, 0.5f, -1});
    x.requires_grad_(true);
    w.requires_grad_(true);
    x.matmul(w.transpose(0, 1)).backward(g);

    // dX = G @ W; dW = G.T @ X, in the original leaf's [4, 3] layout.
    // All reference values are exactly representable in both FP16 and BF16.
    CheckGradient<T>("dX", x, {6.5f, 2.25f, 5, -4.75f, 2.5f, 2.5f});
    CheckGradient<T>("dW", w, {-5.5f, -3, 2.25f, 2, 3, -1.5f, 3.5f, -3.5f, 0.5f, 0, -7, 2.5f});
}

void CheckLargerOutput() {
    constexpr int m = 17;
    constexpr int k = 5;
    constexpr int n = 19;
    const std::vector<float> a(m * k, 2.0f);
    const std::vector<float> b(k * n, 3.0f);
    const Tensor lhs(a.data(), {m, k}, Dtype::kFloat32, kDevice);
    const Tensor rhs(b.data(), {k, n}, Dtype::kFloat32, kDevice);
    const Tensor result = lhs.matmul(rhs).to(Device::kCPU);
    const auto* values = static_cast<const float*>(result.data_ptr());
    for (int i = 0; i < m * n; ++i) {
        if (values[i] != 30.0f) throw std::runtime_error("matmul result for 17 x 19 output");
    }
}

void CheckOutReuse() {
    const float left[] = {1.0f, 2.0f};
    const float right[] = {3.0f, 4.0f};
    Tensor a(left, {1, 2}, Dtype::kFloat32, kDevice);
    Tensor b(right, {2, 1}, Dtype::kFloat32, kDevice);
    Tensor out({1, 1}, Dtype::kFloat32, kDevice);
    void* address = out.data_ptr();
    const auto version = out.version();
    matmul_out(a, b, out);
    const Tensor host = out.to(Device::kCPU);
    if (out.data_ptr() != address || out.version() != version + 1 ||
        *static_cast<const float*>(host.data_ptr()) != 11.0f) {
        throw std::runtime_error("matmul_out must reuse storage and update its version");
    }
    bool rejected = false;
    try { matmul_out(a, b, a); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("matmul_out must reject aliased output");
}
}  // namespace

int main() {
    try {
#ifdef MATMUL_TEST_CUDA
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        CheckFloat();
        CheckBackward();
        CheckLinearBackward<float>(Dtype::kFloat32);
        CheckLinearBackward<Float16>(Dtype::kFloat16);
        CheckLinearBackward<BFloat16>(Dtype::kBFloat16);
        CheckLargerOutput();
        CheckOutReuse();
        CheckHalf<EncodeFloat16, DecodeFloat16>(Dtype::kFloat16);
        CheckHalf<EncodeBFloat16, DecodeBFloat16>(Dtype::kBFloat16);
        CheckHalfTiles(Dtype::kFloat16);
        CheckHalfTiles(Dtype::kBFloat16);
        CheckHalfLongK(Dtype::kFloat16);
        CheckHalfLongK(Dtype::kBFloat16);
        CheckBF16Projection(1, 576, 37);
        CheckBF16Projection(3, 130, 19);
        CheckBF16Projection(5, 128, 7, 1);
        CheckBF16Projection(6, 576, 35);
        CheckBF16Projection(8, 64, 13, 2);
        CheckBF16Projection(9, 64, 17);
        CheckBF16Projection(1, 513, 4097, 1);
        // 连续投影：K 分片不满、各档 token 尾行和跨过首个 64 行块的情况。
        CheckBF16Projection(2, 64, 16, 0, 0);
        CheckBF16Projection(8, 576, 48, 0, 0);
        CheckBF16Projection(9, 96, 32, 0, 0);
        CheckBF16Projection(17, 160, 32, 0, 0);
        CheckBF16Projection(33, 64, 32, 0, 0);
        CheckBF16Projection(65, 576, 48, 0, 0);
        CheckBF16Projection(128, 160, 32, 0, 0);
        if (kDevice == Device::kCPU) CheckTinyBF16CPU();
        CheckInteger<std::int8_t>(Dtype::kInt8);
        CheckInteger<std::uint8_t>(Dtype::kUInt8);
        CheckInteger<std::int16_t>(Dtype::kInt16);
        CheckInteger<std::int32_t>(Dtype::kInt32);
        CheckInteger<std::int64_t>(Dtype::kInt64);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
