#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef ACTIVATION_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/ops/activation.h"
#include "mini_infer/core/autograd/autograd.h"

namespace {
using namespace mtensor;

template <typename T>
void Near(const Tensor& tensor, const float* expected, float rel_tol, float abs_tol = 0) {
    const Tensor host = tensor.contiguous().to(Device::kCPU);
    const auto* p = static_cast<const T*>(host.data_ptr());
    for (std::size_t i = 0; i < host.numel(); ++i) {
        if (!(std::abs(static_cast<float>(p[i]) - expected[i]) <= abs_tol + rel_tol * std::abs(expected[i]))) {
            std::cerr << "activation mismatch at " << i << ": actual="
                      << static_cast<float>(p[i]) << " expected=" << expected[i]
                      << " rtol=" << rel_tol << " atol=" << abs_tol << std::endl;
            throw std::runtime_error("unexpected activation value");
        }
    }
}

template <typename T>
void CheckFloating(Device device, Dtype dtype, float tol) {
    const T values[] = {T(-12), T(1), T(0), T(-1)};
    Tensor x(values, {2, 2}, dtype, device);
    x.requires_grad_(true);
    const Tensor v = x.transpose(0, 1);
    Tensor y = sigmoid(v);
    const float s[] = {6.144175e-6f, 0.5f, 0.7310586f, 0.2689414f};
    if (y.shape() != v.shape() || y.device() != device || y.dtype() != dtype)
        throw std::runtime_error("incorrect sigmoid metadata");
    Near<T>(y, s, tol);
    const float f[] = {-12 * s[0], 0, s[2], -s[3]};
    Tensor z = silu(v);
    if (z.shape() != v.shape() || z.device() != device || z.dtype() != dtype || !z.grad_node())
        throw std::runtime_error("incorrect silu metadata or missing backward node");
    Near<T>(z, f, tol);
    const T grads[] = {T(2), T(1), T(3), T(4)};
    const Tensor g(grads, {2, 2}, dtype, device);
    z.backward(g);
    const float dz[] = {2*s[0]*(1-12*(1-s[0])), 3*s[2]*(2-s[2]), 0.5f, 4*s[3]*s[3]};
    Near<T>(x.grad(), dz, tol);
    x.zero_grad();
    y.backward(g);
    const float dx[] = {2*s[0]*(1-s[0]), 3*s[2]*(1-s[2]), 0.25f, 4*s[3]*(1-s[3])};
    Near<T>(x.grad(), dx, tol);
    Tensor input_check = sigmoid(v);
    Tensor silu_input_check = silu(v);
    x.zero_();
    bool input_rejected = false;
    try { input_check.backward(g); } catch (const std::logic_error&) { input_rejected = true; }
    if (!input_rejected) throw std::runtime_error("sigmoid accepted a modified input");
    bool silu_input_rejected = false;
    try { silu_input_check.backward(g); } catch (const std::logic_error&) { silu_input_rejected = true; }
    if (!silu_input_rejected) throw std::runtime_error("silu accepted a modified input");

    y = sigmoid(v);
    y.zero_();
    try { y.backward(g); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("sigmoid accepted a modified output");
}

template <typename T>
void CheckSiluForward(Device device, Dtype dtype, double rtol) {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> samples = {
        -200, -104, -100, -90, std::nextafter(-80.0f, -inf), -80,
        std::nextafter(-80.0f, inf), -20, -17, -1, -0.0f, 0, 1, 20, 200,
        -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
        -inf, inf, std::numeric_limits<float>::quiet_NaN()};
    std::vector<T> values;
    for (float v : samples) values.emplace_back(v);
    const Tensor x(values.data(), {static_cast<int>(values.size())}, dtype, device);
    NogradNode no_grad;
    const Tensor y = silu(x);
    if (y.grad_node()) throw std::runtime_error("silu built a graph under no-grad");
    const Tensor host = y.to(Device::kCPU);
    const auto* actual = static_cast<const T*>(host.data_ptr());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double v = static_cast<float>(values[i]);
        const double t = std::exp(-std::abs(v));
        const double exact = v >= 0 ? v/(1+t) : v*t/(1+t);
        const T rounded(static_cast<float>(exact));
        const float expected = static_cast<float>(rounded);
        const float got = static_cast<float>(actual[i]);
        if (std::isnan(expected)) {
            if (!std::isnan(got)) throw std::runtime_error("silu NaN mismatch");
        } else if (std::isinf(expected)) {
            if (got != expected) throw std::runtime_error("silu infinity mismatch");
        } else if (!std::isfinite(got) || ((got == 0) != (expected == 0)) ||
                   std::abs(got-exact) > 1e-5 + rtol*std::abs(exact)) {
            throw std::runtime_error("silu forward tail or tolerance mismatch");
        }
        if (v == 0 && std::signbit(got) != std::signbit(v))
            throw std::runtime_error("silu zero sign mismatch");
    }
}

void CheckSiluLayouts(Device device, Dtype dtype) {
    // 转置视图走标量路径。覆盖所有 16 位编码，额外一行用于检查非对齐起点和奇数长度。
    constexpr int rows = 257, cols = 256, count = rows * cols;
    std::vector<std::uint16_t> bits(count);
    std::iota(bits.begin(), bits.end(), std::uint16_t{0});
    const auto view = Tensor(bits.data(), {rows, cols}, dtype, device).transpose(0, 1);
    const auto expected = silu(view).to(Device::kCPU).reshape({count});
    const auto flat = view.contiguous().reshape({count});
    const auto check = [&](int offset, int length) {
        const auto actual = silu(flat.narrow(0, offset, length)).to(Device::kCPU);
        const auto ref = expected.narrow(0, offset, length);
        if (std::memcmp(actual.data_ptr(), ref.data_ptr(), ref.nbytes()) != 0)
            throw std::runtime_error("silu output bits changed with input layout");
    };
    check(0, count);
    check(1, count - 2);
    check(0, count - 1);
    if (device == Device::kCPU && dtype == Dtype::kBFloat16) {
        // 转置后的相邻编码相差 256，能反复覆盖同一缓存槽；与标量路径逐位比较。
        for (int length : {576, 1023, 1024, 1025, 576}) check(1, length);
        // 并行门槛两侧和末段有余数时，逐元素检查各段的起止位置。
        for (int length : {8191, 8192, 8193, 9 * 1536 + 1}) check(1, length);
    }
}

template <typename T>
void CheckSwiGLU(Device device, Dtype dtype) {
    const T gates[] = {T(0), T(40), T(-90), T(1.25f), T(-12), T(-0.0f), T(-1.5f), T(2)};
    const T ups[] = {T(3), T(-2), T(8), T(-1.5f), T(5), T(-3), T(0.25f), T(7)};
    const Tensor gate(gates, {8}, dtype, device), up(ups, {8}, dtype, device);
    {
        NogradNode no_grad;
        const auto check = [&](const Tensor& g, const Tensor& u) {
            const auto expected = (silu(g) * u).to(Device::kCPU);
            const auto y = swiglu(g, u);
            if (y.shape() != g.shape() || y.dtype() != dtype || y.device() != device || y.grad_node())
                throw std::runtime_error("incorrect swiglu inference metadata");
            const auto actual = y.to(Device::kCPU);
            if (std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) != 0)
                throw std::runtime_error("swiglu differs from silu(gate) * up");
        };
        // 成对计算和标量路径都要保留 SiLU 写回原精度后的舍入。
        check(gate, up);
        const auto large_gate = gate.broadcast({8192, 8}).contiguous();
        const auto large_up = up.broadcast({8192, 8}).contiguous();
        check(large_gate, large_up);
        // 首地址错开一个元素，覆盖建表边界、非整块和不足 8 个元素的尾部。
        for (int length : {1023, 1024, 1027, 9 * 1536 + 1}) {
            check(large_gate.reshape({65536}).narrow(0, 1, length),
                  large_up.reshape({65536}).narrow(0, 1, length));
        }
        check(gate.narrow(0, 0, 6), up.narrow(0, 1, 6));
        check(gate.narrow(0, 1, 6), up.narrow(0, 0, 6));
        check(gate.narrow(0, 0, 7), up.narrow(0, 0, 7));
        check(gate.reshape({2, 4}).transpose(0, 1), up.reshape({4, 2}));
        check(gate.reshape({4, 2}), up.reshape({2, 4}).transpose(0, 1));
    }

    // gate 为 0 和 40 时，SiLU 的导数在三种精度下分别为 0.5 和 1。
    Tensor g = gate.narrow(0, 0, 2), u = up.narrow(0, 0, 2);
    g.requires_grad_(true);
    u.requires_grad_(true);
    const T upstream[] = {T(4), T(3)};
    swiglu(g, u).backward(Tensor(upstream, {2}, dtype, device));
    if (!g.has_grad() || !u.has_grad()) throw std::runtime_error("missing swiglu gradient");
    const float dg[] = {6, -6}, du[] = {0, 120};
    Near<T>(g.grad(), dg, 0);
    Near<T>(u.grad(), du, 0);
}

void CheckSwiGLUInputs(Device device) {
    const auto reject = [](const Tensor& gate, const Tensor& up) {
        try {
            swiglu(gate, up);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("swiglu accepted invalid inputs");
    };
    const auto x = full({2, 2}, 1, Dtype::kFloat32, device);
    const auto integers = full({2, 2}, 1, Dtype::kInt32, device);
    reject(x, x[0]); // 可广播，但形状不同。
    reject(x, x.to(Dtype::kFloat16));
    reject(integers, integers);
    if (device == Device::kCUDA) reject(x, x.to(Device::kCPU));
}

void CheckGateUpSwiGLU(Device device) {
    NogradNode no_grad;
    constexpr auto dtype = Dtype::kBFloat16;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-0.5f, 0.5f);
    const auto matrix = [&](int rows, int cols) {
        std::vector<BFloat16> data;
        data.reserve(rows * cols);
        for (int i = 0; i < rows * cols; ++i) data.emplace_back(sample(rng));
        return Tensor(data.data(), {rows, cols}, dtype, device);
    };
    const auto check = [&](const Tensor& x, const Tensor& gate, const Tensor& up) {
        const auto g = x.matmul(gate.transpose(0, 1));
        const auto u = x.matmul(up.transpose(0, 1));
        const auto expected = swiglu(g, u).to(Device::kCPU);
        const auto y = gate_up_swiglu(x, gate, up);
        if (y.shape() != g.shape() || y.dtype() != x.dtype() || y.device() != device || y.grad_node())
            throw std::runtime_error("incorrect gate_up_swiglu inference metadata");
        const auto actual = y.to(Device::kCPU);
        if (std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) != 0)
            throw std::runtime_error("gate_up_swiglu changed projection or activation rounding");

        Tensor out(g.shape(), g.dtype(), device);
        const bool needs_up = gate_up_swiglu_needs_up_buffer(x, gate, up);
        Tensor up_buffer = needs_up ? Tensor(g.shape(), g.dtype(), device) : Tensor{};
        auto& result = gate_up_swiglu_out(x, gate, up, out, needs_up ? &up_buffer : nullptr);
        if (&result != &out || out.version() != 1 || (needs_up && up_buffer.version() != 1))
            throw std::runtime_error("gate_up_swiglu_out must write each supplied buffer once");
        if (std::memcmp(out.to(Device::kCPU).data_ptr(), expected.data_ptr(), expected.nbytes()) != 0)
            throw std::runtime_error("gate_up_swiglu_out differs from separate projections");
    };

    // 覆盖单行归约、各投影分块的边界和尾行。权重保留 Linear 的 [N, K] 布局。
    const auto x = matrix(257, 576), gate = matrix(32, 576), up = matrix(32, 576);
    for (int m : {1, 2, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257})
        check(x.narrow(0, 0, m), gate, up);
    // K 只有三个 32 元素分块，g = -90，检查 SiLU 负尾部。
    check(full({9, 96}, 1, dtype, device), full({16, 96}, -0.9375f, dtype, device),
          full({16, 96}, 0.5f, dtype, device));
    // 单行视图即使连续也可能有奇数行步幅。用抵消项区分通用矩乘与 GEMV 的归约顺序。
    std::vector<BFloat16> terms(16 * 64, BFloat16(0));
    for (int i = 0; i < 16; ++i) {
        terms[i * 64] = BFloat16(0x1p30f);
        terms[i * 64 + 16] = BFloat16(1);
        terms[i * 64 + 32] = BFloat16(-0x1p30f);
    }
    check(full({1, 65}, 1, dtype, device).narrow(1, 0, 64), full({16, 64}, 1.0f / 64, dtype, device),
          Tensor(terms.data(), {16, 64}, dtype, device));
    check(matrix(3, 63), matrix(17, 63), matrix(17, 63));
    check(x.narrow(0, 0, 8), matrix(576, 32).transpose(0, 1), up);
    const auto misaligned = x.reshape({257 * 576}).narrow(0, 1, 8 * 576).reshape({8, 576});
    if (!gate_up_swiglu_needs_up_buffer(misaligned, gate, up))
        throw std::runtime_error("unaligned BF16 input needs a separate up projection");
    check(misaligned, gate, up);
    for (auto type : {Dtype::kFloat16, Dtype::kFloat32}) {
        const auto cast = [type](const Tensor& t) { return t.to(Dtype::kFloat32).to(type); };
        check(cast(x.narrow(0, 0, 2)), cast(gate), cast(up));
    }

    const auto reject = [](const Tensor& a, const Tensor& b, const Tensor& c) {
        const auto expect_invalid = [&](auto op, const char* message) {
            try {
                op(a, b, c);
            } catch (const std::invalid_argument&) {
                return;
            }
            throw std::runtime_error(message);
        };
        expect_invalid(gate_up_swiglu_needs_up_buffer, "gate_up_swiglu buffer query accepted invalid inputs");
        expect_invalid(gate_up_swiglu, "gate_up_swiglu accepted invalid inputs");
    };
    reject(x[0], gate, up);
    reject(x.narrow(1, 0, 575), gate, up);
    reject(x, gate, up.narrow(0, 0, 31));
    reject(x, gate.to(Dtype::kFloat32), up);
    const auto integers = full({2, 2}, 1, Dtype::kInt32, device);
    reject(integers, integers, integers);
    if (device == Device::kCUDA) reject(x, gate, up.to(Device::kCPU));
}

void CheckGateUpSwiGLUOutInputs(Device device) {
    const auto x = full({2, 2}, 1, Dtype::kFloat32, device);
    auto gate = x.clone(), up = x.clone();
    Tensor out(x.shape(), x.dtype(), device), up_buffer(x.shape(), x.dtype(), device);
    const auto reject = [&](Tensor& dst, Tensor* up_output) {
        try {
            gate_up_swiglu_out(x, gate, up, dst, up_output);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("gate_up_swiglu_out accepted invalid buffers or grad mode");
    };
    reject(out, &up_buffer);
    NoGradGuard no_grad;
    reject(out, nullptr);
    reject(out, &out);
    reject(up, &up_buffer);
    reject(out, &gate);
    if (out.version() || up_buffer.version() || gate.version() || up.version())
        throw std::runtime_error("gate_up_swiglu_out wrote before checking both buffers");
}

void CheckPackedGateUpSwiGLU() {
    constexpr auto dtype = Dtype::kBFloat16;
    const auto x = full({2, 8}, 0.5f, dtype);
    auto gate = full({32, 8}, 0.25f, dtype);
    auto up = full({32, 8}, 0.5f, dtype);
    gate[3][2].fill_(1.0f);
    up[17][5].fill_(-1.0f);
    // 手工构造两种布局，不依赖本机的 AVX2 / BF16 指令集。
    const auto packed_gate = gate.reshape({2, 16, 8, 1}).transpose(1, 2).contiguous();
    const auto packed_up = up.reshape({2, 16, 4, 2}).transpose(1, 2).contiguous();
    if (!gate_up_swiglu_needs_up_buffer(x, packed_gate, up))
        throw std::runtime_error("packed CPU projections need an up buffer");
    try {
        gate_up_swiglu(x, gate, packed_up);
        throw std::runtime_error("packed gate_up_swiglu accepted grad mode");
    } catch (const std::invalid_argument&) {
    }

    NoGradGuard no_grad;
    const auto expected = gate_up_swiglu(x, gate, up);
    const auto check = [&](const Tensor& g, const Tensor& u) {
        const auto y = gate_up_swiglu(x, g, u);
        Tensor out(expected.shape(), dtype), buffer(expected.shape(), dtype);
        gate_up_swiglu_out(x, g, u, out, &buffer);
        if (y.shape() != expected.shape() || std::memcmp(y.data_ptr(), expected.data_ptr(), expected.nbytes()) ||
            std::memcmp(out.data_ptr(), expected.data_ptr(), expected.nbytes()) || out.version() != 1 || buffer.version() != 1)
            throw std::runtime_error("gate_up_swiglu changed packed projection results");
    };
    check(packed_gate, up);
    check(gate, packed_up);
    check(packed_gate, packed_up);
}

void CheckGateUpSwiGLUBackward(Device device) {
    // 即使形状满足融合条件，训练也必须保留两个投影的反向路径。
    constexpr auto dtype = Dtype::kBFloat16;
    auto x = full({8, 64}, 0.5f, dtype, device);
    auto gate = full({16, 64}, 1.25f, dtype, device);
    auto up = full({16, 64}, 0.5f, dtype, device);
    x.requires_grad_(true);
    gate.requires_grad_(true);
    up.requires_grad_(true);
    if (gate_up_swiglu_needs_up_buffer(x, gate, up) != (device == Device::kCPU))
        throw std::runtime_error("inference buffer requirements must not depend on grad mode");
    gate_up_swiglu(x, gate, up).backward(full({8, 16}, 1, dtype, device));
    if (!x.has_grad() || !gate.has_grad() || !up.has_grad())
        throw std::runtime_error("missing gate_up_swiglu gradient");
    // g = 40，u = 16，故 dg = 16、du = 40；dx = 16*(1.25*dg + 0.5*du)，两组权重梯度分别为 8*0.5*(dg, du)。
    Near<BFloat16>(x.grad(), std::vector<float>(x.numel(), 640).data(), 0);
    Near<BFloat16>(gate.grad(), std::vector<float>(gate.numel(), 64).data(), 0);
    Near<BFloat16>(up.grad(), std::vector<float>(up.numel(), 160).data(), 0);
}

void CheckSiluBackwardLargeGradient(Device device) {
    const float largest = std::numeric_limits<float>::max();
    const float values[] = {-200, -200, 200, 200};
    const float gradients[] = {largest, -largest, largest, -largest};
    const float expected[] = {0, 0, largest, -largest};
    Tensor x(values, {4}, Dtype::kFloat32, device);
    x.requires_grad_(true);
    Tensor y = silu(x);
    y.backward(Tensor(gradients, {4}, Dtype::kFloat32, device));
    Near<float>(x.grad(), expected, 0);
}

template <typename T>
void CheckHalfActivationEdges(Device device, Dtype dtype, float largest, float rtol) {
    // 按精度选取 SiLU 导数提前舍入后会变成 1 或 0 的输入。
    const bool fp16 = dtype == Dtype::kFloat16;
    const T values[] = {T(-1.384765625f), T(fp16 ? 1.2802734375f : 1.2890625f), T(fp16 ? -22.0f : -104.0f)};
    Tensor x(values, {3}, dtype, device);
    const auto probability = sigmoid(x).to(Device::kCPU);
    const float actual = static_cast<float>(*static_cast<const T*>(probability.data_ptr()));
    const double v = static_cast<float>(values[0]);
    const float expected = static_cast<float>(T(static_cast<float>(1.0 / (1.0 + std::exp(-v)))));
    if (!(std::abs(actual - expected) <= 1e-5 + rtol * expected))
        throw std::runtime_error("negative sigmoid lost precision");

    x.requires_grad_(true);
    silu(x).backward(full({3}, largest, dtype, device));
    const Tensor grad = x.grad().to(Device::kCPU);
    const auto* dx = static_cast<const T*>(grad.data_ptr());
    if (static_cast<float>(dx[1]) != std::numeric_limits<float>::infinity())
        throw std::runtime_error("silu gradient overflow masked by early rounding");
    const double tail_input = static_cast<float>(values[2]);
    const double t = std::exp(tail_input);
    const double tail = largest * t * (1.0 + tail_input + t) / ((1.0 + t) * (1.0 + t));
    if (!(std::abs(static_cast<float>(dx[2]) - tail) <= 1e-5 + rtol * std::abs(tail)))
        throw std::runtime_error("silu gradient underflow before scaling");
}

template <typename T>
void CheckSigmoidBackwardPrecision(Device device, Dtype dtype, float largest, float rtol) {
    // 包含 BF16 的四个失败样本、正负尾部和正向饱和输入，跨过两个 CUDA block。
    constexpr int count = 513;
    const float inputs[] = {-92, -92, -90.5f, -90.5f, 12, -12, 0, 8};
    const float gradients[] = {largest, -largest, largest, -largest, largest, -largest, 1, 1};
    std::vector<T> values, upstream;
    std::vector<float> expected;
    for (int i = 0; i < count; ++i) {
        values.emplace_back(inputs[i % 8]);
        upstream.emplace_back(gradients[i % 8]);
        const double x = static_cast<float>(values.back());
        const double g = static_cast<float>(upstream.back());
        const double t = std::exp(-std::abs(x));
        const double denominator = 1 + t;
        const double exact = g * t / (denominator * denominator);
        const T rounded(static_cast<float>(exact));
        expected.push_back(static_cast<float>(rounded));
    }
    Tensor x_storage(std::vector<int>{count, 2}, dtype, device);
    Tensor g_storage(std::vector<int>{count, 3}, dtype, device);
    Tensor x = x_storage.transpose(0, 1)[1];
    Tensor g = g_storage.transpose(0, 1)[2];
    x.copy_(Tensor(values.data(), {count}, dtype, device));
    g.copy_(Tensor(upstream.data(), {count}, dtype, device));
    x.requires_grad_(true);
    Tensor y = sigmoid(x);
    {
        // 直接验证非连续上游梯度；引擎入口会先 clone 梯度。
        NogradNode no_grad;
        const auto gradients = y.grad_node()->backward(g);
        if (gradients.size() != 1 || gradients[0].shape() != x.shape() ||
            gradients[0].dtype() != dtype || gradients[0].device() != device)
            throw std::runtime_error("incorrect sigmoid gradient metadata");
        Near<T>(gradients[0], expected.data(), rtol, 1e-5f);
    }
    y.backward(g);
    Near<T>(x.grad(), expected.data(), rtol, 1e-5f);

    const T zero(0), one(1);
    Tensor scalar(&zero, {}, dtype, device);
    scalar.requires_grad_(true);
    sigmoid(scalar).backward(Tensor(&one, {}, dtype, device));
    const float scalar_expected = 0.25f;
    Near<T>(scalar.grad(), &scalar_expected, 0);
}

template <typename T>
void CheckSiluBackwardPrecision(Device device, Dtype dtype, float largest, float rtol) {
    constexpr int count = 513;
    const float x0 = -1.2784645557403564f;
    const float inputs[] = {-1.267578125f, -2.84375f, -1.1953125f, -1.34375f, 0, 12,
                            x0, std::nextafter(x0, 0.0f), x0};
    const float grads[] = {1, -0.5f, 1, -0.5f, 2, 3, largest, largest, -largest};
    std::vector<T> values, upstream;
    std::vector<float> expected;
    for (int i = 0; i < count; ++i) {
        values.emplace_back(inputs[i % 9]);
        upstream.emplace_back(grads[i % 9]);
        const double x = static_cast<float>(values.back());
        const double g = static_cast<float>(upstream.back());
        const double t = std::exp(-std::abs(x));
        const double s = x >= 0 ? 1 / (1 + t) : t / (1 + t);
        const double denominator = 1 + t;
        const double exact = g * (s + x * t / (denominator * denominator));
        const T rounded(static_cast<float>(exact));
        expected.push_back(static_cast<float>(rounded));
    }
    Tensor xs(std::vector<int>{count, 2}, dtype, device);
    Tensor gs(std::vector<int>{count, 3}, dtype, device);
    Tensor x = xs.transpose(0, 1)[1];
    Tensor g = gs.transpose(0, 1)[2];
    x.copy_(Tensor(values.data(), {count}, dtype, device));
    g.copy_(Tensor(upstream.data(), {count}, dtype, device));
    x.requires_grad_(true);
    Tensor y = silu(x);
    {
        NogradNode no_grad;
        const auto dx = y.grad_node()->backward(g);
        if (dx.size() != 1 || dx[0].shape() != x.shape() ||
            dx[0].dtype() != dtype || dx[0].device() != device)
            throw std::runtime_error("incorrect silu gradient metadata");
        Near<T>(dx[0], expected.data(), rtol, 1e-5f);
    }
    y.backward(g);
    Near<T>(x.grad(), expected.data(), rtol, 1e-5f);
    const T zero(0), one(1);
    Tensor scalar(&zero, {}, dtype, device);
    scalar.requires_grad_(true);
    silu(scalar).backward(Tensor(&one, {}, dtype, device));
    const float scalar_expected = 0.5f;
    Near<T>(scalar.grad(), &scalar_expected, 0);
}

template <typename T>
void CheckIntegerActivations(Device device, Dtype dtype, T value) {
    Tensor x(&value, {}, dtype, device);
    const float v = static_cast<float>(value);
    const double logit = v;
    const float s = static_cast<float>(1.0 / (1.0 + std::exp(-logit)));
    Tensor y = sigmoid(x);
    if (y.dtype() != Dtype::kFloat32 || y.grad_node())
        throw std::runtime_error("integer sigmoid must return FP32 without a grad node");
    Near<float>(y, &s, 1e-6f);
    const Tensor z = silu(x);
    if (z.dtype() != Dtype::kFloat32 || z.grad_node())
        throw std::runtime_error("integer silu must return FP32 without a grad node");
    const float expected = v * s;
    Near<float>(z, &expected, 1e-6f);

    const T logits[] = {value, static_cast<T>(value + 1), static_cast<T>(value + 2)};
    const Tensor probs = softmax(Tensor(logits, {3}, dtype, device));
    if (probs.dtype() != Dtype::kFloat32 || probs.device() != device ||
        probs.shape() != std::vector<int>{3} || probs.grad_node()) {
        throw std::runtime_error("integer softmax must return FP32 without a grad node");
    }
    const float expected_probs[] = {0.09003057f, 0.24472847f, 0.66524096f};
    Near<float>(probs, expected_probs, 2e-6f);
}

template <typename T>
void CheckSoftmax(Device device, Dtype dtype, float tolerance) {
    // 这些值在 FP16/BF16 中都能精确表示，且直接 exp(100) 会溢出 FP32。
    const T logits[] = {T(100), T(101), T(102), T(-100), T(-101), T(-102)};
    Tensor input(logits, {2, 3}, dtype, device);
    input.requires_grad_(true);
    const Tensor view = input.transpose(0, 1);
    Tensor probs = softmax(view, 0);
    if (probs.shape() != view.shape() || probs.device() != device || probs.dtype() != input.dtype())
        throw std::runtime_error("incorrect softmax metadata");

    const double partition = 1.0 + std::exp(-1.0) + std::exp(-2.0);
    const float a = static_cast<float>(std::exp(-2.0) / partition);
    const float b = static_cast<float>(std::exp(-1.0) / partition);
    const float c = static_cast<float>(1.0 / partition);
    const float expected_view[] = {a, c, b, b, c, a};
    Near<T>(probs, expected_view, tolerance);
    {
        NogradNode guard;
        const float expected[] = {a, b, c, c, b, a};
        const Tensor result = softmax(input);
        if (result.grad_node()) throw std::runtime_error("softmax built a graph under no-grad");
        Near<T>(result, expected, tolerance);
    }

    const T upstream[] = {T(1), T(4), T(2), T(5), T(3), T(6)};
    probs.backward(Tensor(upstream, {3, 2}, dtype, device));
    float expected_grad[6];
    for (int row = 0; row < 2; ++row) {
        double weighted = 0.0;
        for (int col = 0; col < 3; ++col) {
            const int i = 2 * col + row;
            weighted += static_cast<double>(expected_view[i]) * static_cast<float>(upstream[i]);
        }
        for (int col = 0; col < 3; ++col) {
            const int i = 2 * col + row;
            expected_grad[3 * row + col] =
                static_cast<float>(expected_view[i] * (static_cast<float>(upstream[i]) - weighted));
        }
    }
    Near<T>(input.grad(), expected_grad, tolerance, 2e-7f);

    bool invalid_axis = false;
    try { softmax(input, 2); } catch (const std::out_of_range&) { invalid_axis = true; }
    if (!invalid_axis) throw std::runtime_error("softmax accepted an invalid axis");
}

void CheckWideFloat16Softmax(Device device) {
    NogradNode guard;
    // 65536 个 exp(0)=1 的和超出 FP16 上限，但结果 1/65536 可以表示。
    constexpr int width = 65536;
    const Tensor input = full({width}, 0.0f, Dtype::kFloat16, device);
    const Tensor host = softmax(input).to(Device::kCPU);
    const auto* values = static_cast<const std::uint16_t*>(host.data_ptr());
    const auto expected = EncodeFloat16(1.0f / width);
    for (int i = 0; i < width; ++i) {
        if (values[i] != expected) throw std::runtime_error("softmax lost the FP32 denominator");
    }
}
}  // namespace

int main() {
    using namespace mtensor;
#ifdef ACTIVATION_TEST_CUDA
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
        (status == cudaSuccess && count == 0)) return 77;
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    constexpr auto device = Device::kCUDA;
#else
    constexpr auto device = Device::kCPU;
#endif
    CheckFloating<float>(device, Dtype::kFloat32, 1e-6f);
    CheckFloating<Float16>(device, Dtype::kFloat16, 0.01f);
    CheckFloating<BFloat16>(device, Dtype::kBFloat16, 0.02f);
    CheckSiluForward<float>(device, Dtype::kFloat32, 1.3e-6);
    CheckSiluForward<Float16>(device, Dtype::kFloat16, 1e-3);
    CheckSiluForward<BFloat16>(device, Dtype::kBFloat16, 1.6e-2);
    CheckSiluLayouts(device, Dtype::kBFloat16);
    CheckSiluLayouts(device, Dtype::kFloat16);
    CheckSwiGLU<float>(device, Dtype::kFloat32);
    CheckSwiGLU<Float16>(device, Dtype::kFloat16);
    CheckSwiGLU<BFloat16>(device, Dtype::kBFloat16);
    CheckSwiGLUInputs(device);
    CheckGateUpSwiGLU(device);
    if (device == Device::kCPU) CheckPackedGateUpSwiGLU();
    CheckGateUpSwiGLUOutInputs(device);
    CheckGateUpSwiGLUBackward(device);
    CheckSiluBackwardLargeGradient(device);
    CheckHalfActivationEdges<Float16>(device, Dtype::kFloat16, 65504.0f, 1e-3f);
    CheckHalfActivationEdges<BFloat16>(device, Dtype::kBFloat16, 0x1.fep127f, 1.6e-2f);
    CheckSiluBackwardPrecision<float>(device, Dtype::kFloat32, std::numeric_limits<float>::max(), 1.3e-6f);
    CheckSiluBackwardPrecision<Float16>(device, Dtype::kFloat16, 65504.0f, 1e-3f);
    CheckSiluBackwardPrecision<BFloat16>(device, Dtype::kBFloat16, 3.3895313892515355e38f, 1.6e-2f);
    CheckSigmoidBackwardPrecision<float>(device, Dtype::kFloat32,
                                        std::numeric_limits<float>::max(), 1.3e-6f);
    CheckSigmoidBackwardPrecision<Float16>(device, Dtype::kFloat16, 65504.0f, 1e-3f);
    CheckSigmoidBackwardPrecision<BFloat16>(device, Dtype::kBFloat16,
                                           3.3895313892515355e38f, 1.6e-2f);
    CheckIntegerActivations<std::uint8_t>(device, Dtype::kUInt8, 1);
    CheckIntegerActivations<std::int8_t>(device, Dtype::kInt8, -12);
    CheckIntegerActivations<std::int16_t>(device, Dtype::kInt16, -20);
    CheckIntegerActivations<std::int32_t>(device, Dtype::kInt32, 20);
    CheckIntegerActivations<std::int64_t>(device, Dtype::kInt64, 2);
    CheckSoftmax<float>(device, Dtype::kFloat32, 4e-6f);
    CheckSoftmax<Float16>(device, Dtype::kFloat16, 1e-3f);
    CheckSoftmax<BFloat16>(device, Dtype::kBFloat16, 5e-3f);
    CheckWideFloat16Softmax(device);
}
