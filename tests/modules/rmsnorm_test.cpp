#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef RMSNORM_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/nn/modules/rmsnorm.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/ops/norm.h"

namespace {
using namespace mtensor;
#ifdef RMSNORM_TEST_CUDA
constexpr Device kDevice = Device::kCUDA;
#else
constexpr Device kDevice = Device::kCPU;
#endif

void Require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void CheckSizedRMSNorm() {
    RMSNorm layer(2, 3.0f, kDevice);
    layer.initialize_weights({{"", WeightInitKind::kOnes}});
    const auto parameters = layer.parameters();
    Require(parameters.size() == 1 && parameters[0].shape() == std::vector<int>{2} &&
                parameters[0].requires_grad(),
            "RMSNorm must register its trainable scale");
    const Tensor host = parameters[0].to(Device::kCPU);
    const auto* scale = static_cast<const float*>(host.data_ptr());
    Require(scale[0] == 1.0f && scale[1] == 1.0f, "RMSNorm scale initialization");

    const float values[] = {1.0f, -1.0f};
    const Tensor x(values, {1, 2}, Dtype::kFloat32, kDevice);
    layer(x).sum().backward();
    const Tensor gradient = parameters[0].grad().to(Device::kCPU);
    Require(gradient.shape() == std::vector<int>{2}, "RMSNorm registered scale gradient shape");
    const auto* data = static_cast<const float*>(gradient.data_ptr());
    Require(data[0] == 0.5f && data[1] == -0.5f, "RMSNorm registered scale gradient values");
}

template <typename T>
void CheckStructure(Dtype dtype) {
    const T xv[] = {T(1), T(-1), T(1), T(-1)};
    const T wv[] = {T(2), T(-1)};
    const T gv[] = {T(1), T(2), T(3), T(4)};
    Tensor x(xv, {2, 2}, dtype, kDevice);
    Tensor w(wv, {2}, dtype, kDevice);
    x.requires_grad_(true); w.requires_grad_(true);
    RMSNorm layer(w, 3.0f);
    Module& module = layer;
    Tensor y = module(x);
    Require(y.shape() == x.shape() && y.dtype() == x.dtype() && y.device() == kDevice,
            "RMSNorm output metadata");
    y.backward(Tensor(gv, {2, 2}, dtype, kDevice));
    const float expected_y[] = {1, .5f, 1, .5f};
    const float expected_x[] = {.75f, -.75f, 2.375f, -1.375f};
    const float expected_w[] = {2, -3};
    const Tensor tensors[] = {y, x.grad(), w.grad()};
    const float* expected[] = {expected_y, expected_x, expected_w};
    for (int k = 0; k < 3; ++k) {
        const Tensor host = tensors[k].contiguous().to(Device::kCPU);
        const auto* data = static_cast<const T*>(host.data_ptr());
        for (std::size_t i = 0; i < host.numel(); ++i)
            Require(static_cast<float>(data[i]) == expected[k][i], "RMSNorm forward/input/weight gradient");
    }
    // Module 保存共享权重句柄；同一个图再次反传应累加到原始参数。
    y.backward(Tensor(gv, {2, 2}, dtype, kDevice));
    const Tensor accumulated = w.grad().to(Device::kCPU);
    const auto* dw = static_cast<const T*>(accumulated.data_ptr());
    const float first_grad = static_cast<float>(dw[0]);
    const float second_grad = static_cast<float>(dw[1]);
    Require(first_grad == 4 && second_grad == -6, "RMSNorm gradient accumulation");
    {
        NogradNode guard;
        Require(!module(x).grad_node() && !rms_norm(x, w, 3).grad_node(),
                "RMSNorm built a graph under no-grad");
        Tensor storage({3, 2}, dtype, kDevice);
        auto out = storage.narrow(0, 1, 2);
        const auto version = storage.version();
        Require(&layer.forward_out(x, out) == &out && storage.version() == version + 1 && !out.grad_node(),
                "RMSNorm must write to the supplied view and update its version once");
        const auto buffered = out.to(Device::kCPU);
        const auto reference = y.to(Device::kCPU);
        Require(std::memcmp(buffered.data_ptr(), reference.data_ptr(), reference.nbytes()) == 0,
                "RMSNorm buffered output differs from forward");
    }
    {
        // 行数和特征数均跨过 CUDA 的 256 线程边界。
        Tensor many_rows({257, 257}, dtype, kDevice);
        Tensor wide_weight({257}, dtype, kDevice);
        Tensor upstream({257, 257}, dtype, kDevice);
        many_rows.fill_(1).requires_grad_(true);
        wide_weight.fill_(1).requires_grad_(true);
        upstream.fill_(1);
        Tensor output = rms_norm(many_rows, wide_weight, 3.0f);
        output.backward(upstream);
        const Tensor results[] = {output, many_rows.grad(), wide_weight.grad()};
        const T expected[] = {T(0.5f), T(0.375f), T(128.5f)};
        for (int k = 0; k < 3; ++k) {
            const Tensor host = results[k].to(Device::kCPU);
            const auto* data = static_cast<const T*>(host.data_ptr());
            for (std::size_t i = 0; i < host.numel(); ++i) {
                const float actual_value = static_cast<float>(data[i]);
                const float expected_value = static_cast<float>(expected[k]);
                Require(actual_value == expected_value,
                        "RMSNorm multi-block forward/input/weight gradient");
            }
        }
    }
    {
        // SmolLM2 的 576 维：首行仅末 64 项非零。两行均方值分别为 1、13，加 eps 后开方为 2、4。
        constexpr int features = 576;
        std::vector<T> packed;
        for (int j = 0; j < features; ++j) {
            packed.emplace_back(j % 2 ? 2 : -1);
            packed.emplace_back(j < 512 ? 0 : 3);
            packed.emplace_back(j < features / 2 ? 1 : -5);
        }
        // 把权重和两行输入交错存放，分别检查步长为 3 的视图和连续布局。
        const Tensor view = Tensor(packed.data(), {features, 3}, dtype, kDevice).transpose(0, 1);
        for (const auto& rows : {view, view.contiguous()}) {
            const Tensor host = rms_norm(rows.narrow(0, 1, 2), rows[0], 3.0f).to(Device::kCPU);
            const auto* data = static_cast<const T*>(host.data_ptr());
            for (int j = 0; j < features; ++j) {
                const float scale = static_cast<float>(packed[3 * j]);
                Require(static_cast<float>(data[j]) == static_cast<float>(packed[3 * j + 1]) * scale / 2 &&
                            static_cast<float>(data[features + j]) == static_cast<float>(packed[3 * j + 2]) * scale / 4,
                        "RMSNorm wide row reduction or feature stride");
            }
        }
    }
    {
        // 连续视图也可能从第 2 个元素开始，不能据此假定四元素对齐。
        Tensor storage({13}, dtype, kDevice);
        storage.fill_(1);
        storage.narrow(0, 0, 1).fill_(-1);
        const auto aligned = storage.narrow(0, 0, 12);
        const auto shifted = storage.narrow(0, 1, 12);
        for (const auto& y : {rms_norm(shifted, aligned, 3), rms_norm(aligned, shifted, 3)}) {
            const auto host = y.to(Device::kCPU);
            const auto* data = static_cast<const T*>(host.data_ptr());
            for (int i = 0; i < 12; ++i)
                Require(static_cast<float>(data[i]) == (i == 0 ? -0.5f : 0.5f), "RMSNorm unaligned contiguous view");
        }
    }
    {
        // 每个 warp 覆盖 128 项。检查部分填满的最后一个 warp、整块和超过块容量的回退。
        for (int features : {132, 260, 900, 1024, 1028}) {
            Tensor row({features}, dtype, kDevice);
            row.fill_(1);
            const auto host = rms_norm(row, row, 3.0f).to(Device::kCPU);
            const auto* data = static_cast<const T*>(host.data_ptr());
            for (int i = 0; i < features; ++i)
                Require(static_cast<float>(data[i]) == 0.5f, "RMSNorm partial warp reduction");
        }
    }
    for (bool change_weight : {false, true}) {
        Tensor output = module(x);
        if (change_weight) w.fill_(1);
        else x.fill_(1);
        bool rejected = false;
        try { output.backward(Tensor(gv, {2, 2}, dtype, kDevice)); }
        catch (const std::logic_error&) { rejected = true; }
        Require(rejected, "RMSNorm accepted an input/weight modified after forward");
    }
    auto rejects = [](auto action) {
        try { action(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("RMSNorm accepted invalid arguments");
    };
    Tensor matrix_weight({1, 2}, dtype, kDevice);
    rejects([&] { RMSNorm invalid(matrix_weight, 1e-5f); });
    rejects([&] { rms_norm(x, matrix_weight, 1e-5f); });
    Tensor wrong_length({3}, dtype, kDevice);
    rejects([&] { RMSNorm invalid(wrong_length, 1e-5f); invalid(x); });
    Tensor scalar(xv, {}, dtype, kDevice);
    rejects([&] { module(scalar); });

    Tensor out(x.shape(), dtype, kDevice);
    rejects([&] { layer.forward_out(x, out); });
    NoGradGuard guard;
    auto alias = x.detach();
    auto strided = out.transpose(0, 1);
    rejects([&] { layer.forward_out(x, alias); });
    rejects([&] { layer.forward_out(x, strided); });
    Require(out.version() == 0, "RMSNorm must not write to an invalid output");
}

void CheckBFloat16Rounding() {
    // 首组检查中点舍入，第二组含 NaN，末尾还剩一个标量。
    Tensor x({17}, Dtype::kBFloat16, Device::kCPU);
    x.fill_(1);
    std::vector<BFloat16> scales(17, BFloat16(-3));
    scales[0] = BFloat16::from_bits(1);
    scales[1] = BFloat16::from_bits(3);
    scales[9] = BFloat16::from_bits(0x7fc1);
    const Tensor weight(scales.data(), {17}, Dtype::kBFloat16, Device::kCPU);
    const auto result = rms_norm(x, weight, 3.0f);
    const auto* data = static_cast<const BFloat16*>(result.data_ptr());
    for (int i = 0; i < 17; ++i)
        Require(data[i].bits == EncodeBFloat16(0.5f * static_cast<float>(scales[i])), "RMSNorm BF16 rounding");
}

void CheckSquareSumRange() {
    // 逐项加到首项平方时，小项被舍去；先把小项合并再加则会溢出。
    float values[16][2] = {};
    for (auto& pair : values) pair[0] = 0x1p51f;
    values[0][0] = 0x1.fffffep63f;
    const Tensor view = Tensor(values, {16, 2}, Dtype::kFloat32, kDevice).transpose(0, 1)[0];
    Tensor weight({16}, Dtype::kFloat32, kDevice);
    weight.fill_(1);
    // 同一行分别走连续向量化路径和步长为 2 的通用路径。
    for (const auto& x : {view.contiguous(), view}) {
        const auto host = rms_norm(x, weight, 0.0f).to(Device::kCPU);
        const auto* data = static_cast<const float*>(host.data_ptr());
        Require(std::abs(data[0] - 4.0f) < 1e-5f, "RMSNorm vector sum overflowed");
    }
}

void CheckHalfScaleRange() {
    // 第 1 行 x_hat = 2^-26，乘权重后可表示；第 2 行 g*w 溢出 FP16，但 dx 有限。
    const float xv[] = {0x1p-14f, 8192, 0, 0, 512, 512, 512, 512};
    const float wv[] = {16384, 512, 512, 512};
    const float gv[] = {0, 0, 0, 0, 0, 512, -512, 0};
    Tensor x = Tensor(xv, {2, 4}, Dtype::kFloat32, kDevice).to(Dtype::kFloat16);
    const Tensor w = Tensor(wv, {4}, Dtype::kFloat32, kDevice).to(Dtype::kFloat16);
    const Tensor g = Tensor(gv, {2, 4}, Dtype::kFloat32, kDevice).to(Dtype::kFloat16);
    x.requires_grad_(true);
    Tensor y = rms_norm(x, w, 1e-5f);
    y.backward(g);
    const Tensor out = y.to(Device::kCPU);
    const Tensor dx = x.grad().to(Device::kCPU);
    const auto* grad = static_cast<const Float16*>(dx.data_ptr());
    Require(static_cast<float>(*static_cast<const Float16*>(out.data_ptr())) == 0x1p-12f,
            "RMSNorm lost a tiny normalized input before applying the weight");
    Require(static_cast<float>(grad[5]) == 512 && static_cast<float>(grad[6]) == -512,
            "RMSNorm narrowed the input gradient before scaling");
}

template <typename T>
void WriteTensor(std::ostream& out, const Tensor& tensor, int offset = 0) {
    const Tensor host = tensor.contiguous().to(Device::kCPU);
    const auto* values = static_cast<const T*>(host.data_ptr());
    out << "{\"shape\":[";
    for (std::size_t i = 0; i < tensor.shape().size(); ++i) {
        if (i) out << ',';
        out << tensor.shape()[i];
    }
    out << "],\"stride\":[";
    for (std::size_t i = 0; i < tensor.stride().size(); ++i) {
        if (i) out << ',';
        out << tensor.stride()[i];
    }
    out << "],\"offset\":" << offset << ",\"bits\":[";
    for (std::size_t i = 0; i < host.numel(); ++i) {
        if (i) out << ',';
        std::uint32_t bits = 0;
        std::memcpy(&bits, values + i, sizeof(T));
        out << bits;
    }
    out << "]}";
}

struct Case {
    const char* name;
    std::vector<int> shape;
    float eps = 1e-5f;
    float scale = 1;
    bool strided = false;
};

template <typename T>
void ExportCases(std::ostream& out, Dtype dtype) {
    for (const Case& c : {Case{"vector", {7}}, Case{"matrix", {3, 8}},
                          Case{"tensor3d", {2, 3, 7}},
                          Case{"strided", {2, 3, 7}, 1e-5f, 1, true},
                          Case{"single_feature", {3, 1}, .1f},
                          Case{"zeros", {2, 7}, 1e-5f, 0},
                          Case{"large_eps", {3, 8}, .25f},
                          Case{"small_input", {2, 8}, 1e-5f, 1e-4f},
                          Case{"large_input", {2, 8}, 1e-5f, 300},
                          Case{"wide", {2, 257}}}) {
        std::size_t count = 1;
        for (int d : c.shape) count *= d;
        const int h = c.shape.back();
        std::vector<T> xv, wv, gv;
        for (std::size_t i = 0; i < count; ++i) {
            xv.emplace_back(c.scale * (static_cast<int>(i % 13) - 6) / 4.0f);
            gv.emplace_back((static_cast<int>(i % 7) - 3) / 4.0f);
        }
        for (int j = 0; j < h; ++j) wv.emplace_back((j % 5 - 2) / 2.0f);
        Tensor x(xv.data(), c.shape, dtype, kDevice);
        Tensor w(wv.data(), {h}, dtype, kDevice);
        Tensor g(gv.data(), c.shape, dtype, kDevice);
        if (c.strided) {
            auto shape = c.shape;
            shape.push_back(2);
            Tensor xs(shape, dtype, kDevice);
            const int last_dim = xs.dim() - 1;
            x = xs.narrow(last_dim, 1, 1).squeeze(last_dim);
            shape.back() = 3;
            Tensor gs(shape, dtype, kDevice);
            g = gs.narrow(last_dim, 2, 1).squeeze(last_dim);
            Tensor ws(std::vector<int>{h, 2}, dtype, kDevice);
            w = ws.transpose(0, 1)[1];
            x.copy_(Tensor(xv.data(), c.shape, dtype, kDevice));
            w.copy_(Tensor(wv.data(), {h}, dtype, kDevice));
            g.copy_(Tensor(gv.data(), c.shape, dtype, kDevice));
        }
        x.requires_grad_(true); w.requires_grad_(true);
        RMSNorm layer(w, c.eps);
        Tensor y = layer(x);
        const Tensor direct = rms_norm(x, w, c.eps);
        Require(y.shape() == x.shape() && y.dtype() == dtype && y.device() == kDevice,
                "RMSNorm numerical output metadata");
        const Tensor yh = y.contiguous().to(Device::kCPU);
        const Tensor dh = direct.contiguous().to(Device::kCPU);
        Require(std::memcmp(yh.data_ptr(), dh.data_ptr(), yh.nbytes()) == 0,
                "RMSNorm module differs from functional operator");
        y.backward(g);
        Require(x.grad().shape() == x.shape() && w.grad().shape() == w.shape() &&
                x.grad().dtype() == dtype && w.grad().dtype() == dtype &&
                x.grad().device() == kDevice && w.grad().device() == kDevice,
                "RMSNorm numerical gradient metadata");
        out << "{\"case\":\"" << c.name << "\",\"dtype\":\"" << dtype_name(dtype)
            << "\",\"device\":\"" << (kDevice == Device::kCPU ? "cpu" : "cuda")
            << "\",\"eps\":" << c.eps << ",\"x\":";
        WriteTensor<T>(out, x, c.strided ? 1 : 0);
        out << ",\"weight\":"; WriteTensor<T>(out, w, c.strided ? 1 : 0);
        out << ",\"g\":"; WriteTensor<T>(out, g, c.strided ? 2 : 0);
        out << ",\"forward\":"; WriteTensor<T>(out, y);
        out << ",\"grad_x\":"; WriteTensor<T>(out, x.grad());
        out << ",\"grad_weight\":"; WriteTensor<T>(out, w.grad());
        out << "}\n";
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
#ifdef RMSNORM_TEST_CUDA
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0)) return 77;
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        if (argc == 1) {
            CheckSizedRMSNorm();
            CheckStructure<float>(Dtype::kFloat32);
            CheckStructure<Float16>(Dtype::kFloat16);
            CheckStructure<BFloat16>(Dtype::kBFloat16);
            if constexpr (kDevice == Device::kCPU) CheckBFloat16Rounding();
            CheckSquareSumRange();
            CheckHalfScaleRange();
        } else if (argc == 2) {
            std::ofstream out(argv[1]);
            if (!out) throw std::runtime_error("cannot open RMSNorm sample output");
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.precision(9);  // Preserve the FP32 eps value in the JSON reference.
            ExportCases<float>(out, Dtype::kFloat32);
            ExportCases<Float16>(out, Dtype::kFloat16);
            ExportCases<BFloat16>(out, Dtype::kBFloat16);
        } else {
            throw std::invalid_argument("usage: rmsnorm_test [samples.jsonl]");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
