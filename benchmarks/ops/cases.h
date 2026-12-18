#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include "workload.h"
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/ops.h"

namespace benchmark {

struct Operator {
    Op op;
    const char* name;
};

inline constexpr Operator kOperators[] = {
    {Op::Add, "add"},
    {Op::Sub, "sub"},
    {Op::Mul, "mul"},
    {Op::Div, "div"},
    {Op::Neg, "neg"},
    {Op::Sqrt, "sqrt"},
    {Op::Rsqrt, "rsqrt"},
    {Op::Exp, "exp"},
    {Op::Sigmoid, "sigmoid"},
    {Op::Silu, "silu"},
    {Op::SumAll, "sum_all"},
    {Op::SumLast, "sum_last"},
    {Op::MeanAll, "mean_all"},
    {Op::MeanLast, "mean_last"},
    {Op::Matmul, "matmul"},
    {Op::Linear, "linear"},
    {Op::RMSNorm, "rmsnorm"},
};
inline constexpr float kEps = 1e-5f;

inline std::vector<float> Values(std::mt19937& rng, std::size_t count, float offset = 0.0f) {
    std::uniform_int_distribution<int> distribution(-8, 8);
    std::vector<float> values(count);
    for (auto& value : values) value = offset + distribution(rng) / 16.0f;
    return values;
}

// 同一份主机输入可供 ggml 对比或单独重放。矩阵权重按 [N,K] 存储。
struct HostInputs {
    Op op;
    int rows, cols, outputs;
    std::vector<float> x, b, weight, bias;

    HostInputs(Op op, int rows, int cols, int outputs)
        : op(op), rows(rows), cols(cols), outputs(outputs) {
        std::mt19937 rng(42);
        const auto count = static_cast<std::size_t>(rows) * cols;
        x = Values(rng, count, 1.0f);
        if (op == Op::Add || op == Op::Sub || op == Op::Mul || op == Op::Div) {
            b = Values(rng, count, 1.0f);
        }
        if (op == Op::Rsqrt) b.assign(count, 1.0f); // ggml: 1 / sqrt(x)
        if (op == Op::Matmul || op == Op::Linear) {
            weight = Values(rng, static_cast<std::size_t>(outputs) * cols);
        }
        if (op == Op::Linear) bias.assign(outputs, 0.125f);
        if (op == Op::RMSNorm) weight = Values(rng, cols);
    }
};

struct ForwardCase {
    Op op;
    mtensor::Tensor x, b, weight;
    std::optional<mtensor::Linear> linear;

    ForwardCase(const HostInputs& host, mtensor::Device device, mtensor::Dtype dtype)
        : op(host.op) {
        using namespace mtensor;
        x = Tensor(host.x.data(), {host.rows, host.cols}, Dtype::kFloat32, device).to(dtype);
        if (!host.b.empty() && op != Op::Rsqrt) {
            b = Tensor(host.b.data(), x.shape(), Dtype::kFloat32, device).to(dtype);
        }
        if (op == Op::RMSNorm) {
            weight = Tensor(host.weight.data(), {host.cols}, Dtype::kFloat32, device).to(dtype);
        } else if (op == Op::Matmul || op == Op::Linear) {
            weight = Tensor(host.weight.data(), {host.outputs, host.cols}, Dtype::kFloat32, device).to(dtype);
            if (op == Op::Matmul)
                b = weight.transpose(0, 1);
            else
                linear.emplace(weight, Tensor(host.bias.data(), {host.outputs}, Dtype::kFloat32, device).to(dtype));
        }
    }

    mtensor::Tensor operator()() {
        using namespace mtensor;
        switch (op) {
        case Op::Add:
            return add(x, b);
        case Op::Sub:
            return sub(x, b);
        case Op::Mul:
            return mul(x, b);
        case Op::Div:
            return div(x, b);
        case Op::Neg:
            return neg(x);
        case Op::Sqrt:
            return sqrt(x);
        case Op::Rsqrt:
            return rsqrt(x);
        case Op::Exp:
            return exp(x);
        case Op::Sigmoid:
            return sigmoid(x);
        case Op::Silu:
            return silu(x);
        case Op::SumAll:
            return sum(x);
        case Op::SumLast:
            return sum(x, -1, true);
        case Op::MeanAll:
            return mean(x);
        case Op::MeanLast:
            return mean(x, -1, true);
        case Op::Matmul:
            return matmul(x, b);
        case Op::Linear:
            return (*linear)(x);
        case Op::RMSNorm:
            return rms_norm(x, weight, kEps);
        }
        throw std::logic_error("unhandled mini-infer operator");
    }
};

} // namespace benchmark
