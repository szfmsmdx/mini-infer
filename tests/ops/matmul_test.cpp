#include <algorithm>
#include <cstdint>
#include <cstring>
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
#ifndef MATMUL_TEST_CUDA
#include "core/runtime/cpu_info.h"
#include "core/runtime/memory.h"
#include "ops/matmul/linear_weight.h"
#endif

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

void CheckFloatTiles(Dtype x_dtype, Dtype weight_dtype, Dtype out_dtype) {
    // M、K、N 都有尾块。两个输入从非对齐位置开始，A 还要转置。
    constexpr int m = 17, k = 33, n = 19;
    std::vector<float> a(k * (m + 1)), b(k * (n + 1));
    for (int p = 0; p < k; ++p) {
        for (int i = 0; i < m; ++i) a[p * (m + 1) + i + 1] = (p + 2 * i) % 5 - 2;
        for (int j = 0; j < n; ++j) b[p * (n + 1) + j + 1] = (3 * p + j) % 7 - 3;
        a[p * (m + 1) + 1] = 0;
    }
    // [0,0] = 1 + 5/4096。FP16 写回得到 1 + 4/4096，BF16 得到 1，FP32 保留原值。
    a[1] = 1;
    a[(k - 1) * (m + 1) + 1] = 5.0f / 4096;
    b[1] = b[(k - 1) * (n + 1) + 1] = 1;
    const auto lhs = Tensor(a.data(), {k, m + 1}, Dtype::kFloat32, kDevice)
                         .to(x_dtype)
                         .narrow(1, 1, m)
                         .transpose(0, 1);
    const auto rhs = Tensor(b.data(), {k, n + 1}, Dtype::kFloat32, kDevice)
                         .to(weight_dtype)
                         .narrow(1, 1, n);
    Tensor storage = full({m + 2, n}, 42.0f, out_dtype, kDevice);
    Tensor out = storage.narrow(0, 1, m);
    const auto version = storage.version();
    matmul_out(lhs, rhs, out);
    if (storage.version() != version + 1) throw std::runtime_error("matmul_out must update the view's version once");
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
            if (out_dtype == Dtype::kFloat16) expected = static_cast<float>(Float16(expected));
            if (out_dtype == Dtype::kBFloat16) expected = static_cast<float>(BFloat16(expected));
            if (values[(i + 1) * n + j] != expected) throw std::runtime_error("strided matmul_out rounding");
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
    // 在各档投影中放入不能用 BF16 精确表示的点积，防止先舍入再转回 FP32。
    std::fill_n(x.begin() + offset, k, 0.0f);
    x[offset] = 1;
    x[offset + k - 1] = 1.0f / 512;
    w[offset] = w[offset + k - 1] = 1;

    const auto input = [&](const std::vector<float>& values, int rows) {
        return Tensor(values.data(), {rows, stride}, Dtype::kFloat32, kDevice)
            .to(Dtype::kBFloat16)
            .narrow(1, offset, k);
    };
    const auto lhs = input(x, m);
    const auto rhs = input(w, n).transpose(0, 1);
    const auto host = lhs.matmul(rhs).to(Device::kCPU).to(Dtype::kFloat32);
    const auto* result = static_cast<const float*>(host.data_ptr());
    Tensor out({m, n}, Dtype::kFloat32, kDevice);
    matmul_out(lhs, rhs, out);
    const Tensor direct = out.to(Device::kCPU);
    const auto* logits = static_cast<const float*>(direct.data_ptr());

    // 1 + 1/512 转成 BF16 后应为 1，和 lhs 的首元素相同。
    Tensor mixed({m, n}, Dtype::kFloat32, kDevice);
    auto activation = lhs.to(Dtype::kFloat32);
    activation[0][0].fill_(1.0f + 1.0f / 512);
    matmul_out(activation, rhs, mixed);
    const Tensor converted = mixed.to(Device::kCPU);
    const auto* mixed_logits = static_cast<const float*>(converted.data_ptr());
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float expected = 0;
            for (int p = 0; p < k; ++p) expected += x[i * stride + offset + p] * w[j * stride + offset + p];
            if (logits[i * n + j] != expected || mixed_logits[i * n + j] != expected ||
                result[i * n + j] != static_cast<float>(BFloat16(expected))) {
                throw std::runtime_error("BF16 projection changed the dot product or output row order");
            }
        }
    }
}

#ifndef MATMUL_TEST_CUDA
void CheckBF16RowIsolation() {
    NoGradGuard no_grad;
    constexpr int k = 96, n = 16;
    auto weight = full({n, k}, 0, Dtype::kBFloat16);
    // 两个向量累加器先算 2^25 + 1，单个累加器先抵消正负项。换内核会改变第 0 列。
    weight[0][0].fill_(0x1p25f);
    weight[0][32].fill_(-0x1p25f);
    weight[0][64].fill_(1);
    weight[1][1].fill_(2);
    const auto rhs = weight.transpose(0, 1);
    for (int rows : {2, 8}) {
        auto input = full({rows, k}, 1, Dtype::kBFloat16);
        const auto baseline = input.matmul(rhs);
        input[1][1].fill_(0x1p-60f);
        const auto mixed = input.matmul(rhs);
        const auto* before = static_cast<const BFloat16*>(baseline.data_ptr());
        const auto* after = static_cast<const BFloat16*>(mixed.data_ptr());
        for (int row = 0; row < rows; ++row) {
            if (row != 1 && std::memcmp(before + row * n, after + row * n, n * sizeof(BFloat16)) != 0) {
                throw std::runtime_error("a tiny BF16 activation changed another row");
            }
        }
        if (after[n + 1].bits != EncodeBFloat16(0x1p-59f)) throw std::runtime_error("BF16 fallback row changed");
    }
}

void CheckPackedProjection() {
    NoGradGuard no_grad;
    constexpr int k = 64, n = 32;
    std::vector<float> values(n * k);
    for (int i = 0; i < n * k; ++i) values[i] = static_cast<float>(i % 11 - 5);
    auto weight = Tensor(values.data(), {n, k}, Dtype::kFloat32).to(Dtype::kBFloat16);
    const auto rhs = weight.transpose(0, 1);
    Tensor packed({n, k}, Dtype::kBFloat16);
    {
        auto short_weight = packed.narrow(0, 0, n - 1);
        auto strided = packed.narrow(1, 0, k - 2);
        if (TryPackLinearWeight(weight.data_ptr(), weight) ||
            TryPackLinearWeight(weight.data_ptr(), short_weight) ||
            TryPackLinearWeight(weight.data_ptr(), strided) || packed.version() != 0) {
            throw std::runtime_error("packed an unsupported projection");
        }
    }

    // 模拟地址未对齐的映射区。成功时只改变已有目标的布局，不另分配权重。
    std::vector<unsigned char> bytes(weight.nbytes() + 1);
    std::memcpy(bytes.data() + 1, weight.data_ptr(), weight.nbytes());
    const auto* original = packed.data_ptr();
    bool supported = false;
#ifdef MINI_INFER_X86_AVX2
    supported = cpu::HasAVX2();
#endif
    if (TryPackLinearWeight(bytes.data() + 1, packed) != supported ||
        packed.data_ptr() != original || packed.nbytes() != weight.nbytes() ||
        packed.version() != (supported ? 1u : 0u) || packed.dim() != (supported ? 4 : 2)) {
        throw std::runtime_error("packing must reuse the destination and update it only on success");
    }
    if (!supported) return;
    const auto project = [&](int rows, float first) {
        std::vector<float> x(rows * k);
        for (int i = 0; i < rows * k; ++i) x[i] = static_cast<float>(i % 7 - 3);
        x[0] = first;
        const auto input = Tensor(x.data(), {rows, k}, Dtype::kFloat32).to(Dtype::kBFloat16);
        const auto expected = input.matmul(rhs);
        auto storage = full({rows + 1, n}, 42, Dtype::kBFloat16);
        auto output = storage.narrow(0, 0, rows);
        const auto version = output.version();
        linear_out(input, packed, output);
        const auto* result = static_cast<const BFloat16*>(storage.data_ptr());
        const auto* reference = static_cast<const BFloat16*>(expected.data_ptr());
        if (output.version() != version + 1) throw std::runtime_error("packed output version");
        for (int i = 0; i < (rows + 1) * n; ++i) {
            if (result[i].bits != (i < rows * n ? reference[i].bits : EncodeBFloat16(42))) {
                throw std::runtime_error("packed projection changed a value or wrote past the tail");
            }
        }
    };
    for (int rows : {1, 2, 3, 4, 5, 7, 8, 9, 17}) project(rows, -3);
    for (float extreme : {0x1p-60f, 0x1p60f}) project(1, extreme);
    // 顺序相加会丢掉中间的 1，按向量分组则会先抵消正负两项。
    // 单独修改中间一行，不得切换前后正常行的归约顺序，也不能分配一整张权重。
    weight.zero_();
    weight[0][0].fill_(0x1p25f);
    weight[0][2].fill_(1);
    weight[0][32].fill_(-0x1p25f);
    weight[17][1].fill_(2);
    Tensor cancellation({n, k}, Dtype::kBFloat16);
    if (!TryPackLinearWeight(weight.data_ptr(), cancellation)) throw std::runtime_error("packing failed");
    auto input = full({8, k}, 1, Dtype::kBFloat16);
    Tensor baseline({8, n}, Dtype::kBFloat16), mixed({8, n}, Dtype::kBFloat16);
    linear_out(input, cancellation, baseline);
    input[3][0].fill_(0x1p-60f);
    input[3][1].fill_(3);
    const auto peak = MeasureDeviceMemoryPeak(Device::kCPU, [&] {
        linear_out(input, cancellation, mixed);
    });
    if (peak >= weight.nbytes()) throw std::runtime_error("packed fallback allocated a full projection");
    const auto* before = static_cast<const BFloat16*>(baseline.data_ptr());
    const auto* after = static_cast<const BFloat16*>(mixed.data_ptr());
    for (int row = 0; row < 8; ++row) {
        if (row == 3) continue;
        for (int col = 0; col < n; ++col) {
            const int index = row * n + col;
            if (after[index].bits != before[index].bits) {
                throw std::runtime_error("an extreme activation changed another row");
            }
        }
    }
    if (after[3 * n + 17].bits != EncodeBFloat16(6)) throw std::runtime_error("packed fallback panel offset");

    for (float extreme : {0x1p-60f, 0x1p60f}) {
        weight[0][0].fill_(extreme);
        auto unchanged = full({n, k}, 42, Dtype::kBFloat16);
        const auto version = unchanged.version();
        if (TryPackLinearWeight(weight.data_ptr(), unchanged) || unchanged.version() != version ||
            unchanged.dim() != 2 || static_cast<const BFloat16*>(unchanged.data_ptr())[0].bits != EncodeBFloat16(42)) {
            throw std::runtime_error("unsafe BF16 exponent changed destination");
        }
    }
}
#endif

void CheckTinyBF16CPU() {
    // 检查次正规结果时，两个输入都必须是正规数。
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
    const Tensor y = Tensor(x, {1, 16}, Dtype::kBFloat16).matmul(Tensor(w, {2, 16}, Dtype::kBFloat16).transpose(0, 1));
    const auto* values = static_cast<const std::uint16_t*>(y.data_ptr());
    if (values[0] != EncodeBFloat16(0.015625f) || values[1] != 0x0040u) {
        throw std::runtime_error("BF16 projection flushed a subnormal");
    }
    // 两组 8 项的同一 lane 先相加会溢出，按原顺序求和则正负抵消。
    for (int i = 0; i < 16; ++i) x[i] = i % 2 == 0 ? 0x7f7fu : 0xff7fu;
    const Tensor row(x, {1, 16}, Dtype::kBFloat16);
    const Tensor zero = row.matmul(full({1, 16}, 1.0f, Dtype::kBFloat16).transpose(0, 1));
    if (DecodeBFloat16(zero.data_ptr()) != 0) throw std::runtime_error("BF16 projection overflowed during reduction");

    // 广播后输入行步长为 0。完整块和尾块都要重算溢出的点积，且不能覆盖下一行。
    constexpr int m = 9, n = 17;
    auto storage = full({m + 1, n}, 42, Dtype::kFloat32);
    auto logits = storage.narrow(0, 0, m);
    matmul_out(row.broadcast({m, 16}), full({n, 16}, 1, Dtype::kBFloat16).transpose(0, 1), logits);
    const auto* scores = static_cast<const float*>(storage.data_ptr());
    for (int i = 0; i < (m + 1) * n; ++i) {
        if (scores[i] != (i < m * n ? 0 : 42)) throw std::runtime_error("BF16 projection overflow or out-of-bounds write");
    }
}

void CheckBF16ProjectionFallback() {
    // K 有三个 32 元素块。完整的 4×4 块后接两列极小权重和一列正常尾列。
    constexpr int k = 96;
    std::uint16_t x[k] = {0x7f00u, 0x3f00u};
    std::fill(x + 2, x + k, EncodeBFloat16(1));
    std::uint16_t w[7][k] = {};
    w[0][k - 1] = EncodeBFloat16(1);
    w[1][k - 1] = EncodeBFloat16(3);
    w[2][k - 1] = EncodeBFloat16(4);
    w[3][k - 1] = EncodeBFloat16(2);
    w[4][0] = 0x0001u;
    w[5][1] = 0x0080u;
    w[6][k - 1] = EncodeBFloat16(5);
    // 同一 lane 的两个最大值相加会溢出，按原顺序累加则先抵消，再得到 2。
    w[3][2] = w[3][34] = 0x7f7fu;
    w[3][4] = w[3][36] = 0xff7fu;
    const Tensor input(x, {1, k}, Dtype::kBFloat16);
    const Tensor weight(w, {7, k}, Dtype::kBFloat16);
    const std::uint16_t expected[] = {EncodeBFloat16(1), EncodeBFloat16(3), EncodeBFloat16(4), EncodeBFloat16(2),
                                      EncodeBFloat16(0.015625f), 0x0040u, EncodeBFloat16(5)};
    // 广播覆盖 8 行和尾行；交换操作数后极小值位于激活中。
    for (const auto& out : {input.broadcast({9, k}).matmul(weight.transpose(0, 1)), weight.matmul(input.transpose(0, 1))}) {
        const auto* values = static_cast<const std::uint16_t*>(out.data_ptr());
        for (std::size_t i = 0; i < out.numel(); ++i) {
            if (values[i] != expected[i % 7]) throw std::runtime_error("BF16 projection fallback changed the dot product");
        }
    }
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
    // 输出形状正确，但与左输入共享存储。
    Tensor alias = a.narrow(1, 0, 1);
    bool rejected = false;
    try {
        matmul_out(a, b, alias);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("matmul_out must reject aliased output");

    const auto reject_dtype = [](const Tensor& lhs, const Tensor& rhs, Dtype dtype) {
        Tensor result({1, 1}, dtype, kDevice);
        const auto before = result.version();
        try {
            matmul_out(lhs, rhs, result);
        } catch (const std::invalid_argument&) {
            if (result.version() == before) return;
        }
        throw std::runtime_error("matmul_out must reject invalid dtypes before writing");
    };
    const auto int_rhs = full({2, 1}, 1, Dtype::kInt32, kDevice);
    reject_dtype(a, b, Dtype::kInt32);
    reject_dtype(a, int_rhs, Dtype::kFloat32);
    reject_dtype(full({1, 2}, 1, Dtype::kInt32, kDevice), int_rhs, Dtype::kFloat32);

    // 按权重精度转换激活：1 + 1/512 在 BF16 中舍入到 1，第二项保留 FP32 累加精度。
    const float x[] = {1.0f + 1.0f / 512, 1.0f / 512};
    const Tensor activation(x, {1, 2}, Dtype::kFloat32, kDevice);
    matmul_out(activation, full({2, 1}, 1, Dtype::kBFloat16, kDevice), out);
    if (*static_cast<const float*>(out.to(Device::kCPU).data_ptr()) != 1.0f + 1.0f / 512) {
        throw std::runtime_error("matmul_out must use the weight precision and accumulate in FP32");
    }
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
#ifndef MATMUL_TEST_CUDA
        CheckBF16RowIsolation();
        CheckPackedProjection();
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
        const auto floats = {Dtype::kFloat16, Dtype::kBFloat16, Dtype::kFloat32};
        for (auto x : floats) {
            for (auto w : floats) {
                for (auto out : floats) CheckFloatTiles(x, w, out);
            }
        }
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
        // 32×32 投影：第三、第四个 warp 各只剩一行，以及超出四个 warp 的回退。
        CheckBF16Projection(65, 576, 64, 0, 0);
        CheckBF16Projection(97, 96, 64, 0, 0);
        CheckBF16Projection(128, 160, 32, 0, 0);
        CheckBF16Projection(129, 64, 32, 0, 0);
        if (kDevice == Device::kCPU) {
            // 跨过原来的 8 行边界，同时覆盖不对齐的起点、K 尾项和 N 尾块。
            for (int rows : {8, 9}) CheckBF16Projection(rows, 579, 19, 1);
            // 宽输出按列分工：单行、跨 128 行缓冲区，均有非对齐的末列。
            CheckBF16Projection(1, 579, 193, 1);
            CheckBF16Projection(129, 131, 193, 1);
            // 原生 BF16 分块：跨多个行块，最后一块同时有尾行、尾列和非连续行距。
            CheckBF16Projection(137, 576, 193, 1);
            CheckBF16Projection(35, 1536, 37, 1);
            // 窄投影需要沿行分工，长 K 的最小 4×4 块也可能超过 L1。
            CheckBF16Projection(131, 4096, 15, 1);
            CheckBF16Projection(31, 576, 17, 1);
            // K 有尾项，仍走 AVX2，宽投影覆盖多线程动态分块和末尾余列。
            CheckBF16Projection(8, 513, 2049, 1);
            // 窄输出按行组分工：覆盖单列、奇数列和剩余的 4/2/1 行。
            CheckBF16Projection(119, 259, 3, 1);
            CheckBF16Projection(128, 1024, 1);
            CheckTinyBF16CPU();
            CheckBF16ProjectionFallback();
        }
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
