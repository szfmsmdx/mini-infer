#pragma once

#include <cstdint>
#include <stdexcept>

namespace benchmark {

enum class Op {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Sqrt,
    Rsqrt,
    Exp,
    Sigmoid,
    Silu,
    SumAll,
    SumLast,
    MeanAll,
    MeanLast,
    Matmul,
    Linear,
    RMSNorm
};

// 两个后端共用算子语义上的工作量。输入、参数和输出各计一次，
// 不计临时张量、重复访存或布局转换；bytes 不是实测 DRAM 流量。
struct Workload {
    std::uint64_t flops;
    std::uint64_t bytes;

    double FlopsPerByte() const { return static_cast<double>(flops) / bytes; }
    double Tflops(double ms) const { return flops / (ms * 1e9); }
    double GbPerSecond(double ms) const { return bytes / (ms * 1e6); }
};

// [M,K] @ [K,N]，每次乘加计 2 FLOPs，与权重的物理布局无关。
inline Workload MatmulWorkload(std::uint64_t m, std::uint64_t k, std::uint64_t n, std::uint64_t element_bytes) {
    return {2 * m * k * n, (m * k + k * n + m * n) * element_bytes};
}

// 基本算术、取负、sqrt、rsqrt、exp 各计一次，不能据此推断硬件指令数。
inline Workload EstimateWorkload(Op op, std::uint64_t rows, std::uint64_t cols, std::uint64_t element_bytes) {
    const auto count = rows * cols;
    switch (op) {
    case Op::Add:
    case Op::Sub:
    case Op::Mul:
    case Op::Div:
        return {count, 3 * count * element_bytes};
    case Op::Neg:
    case Op::Sqrt:
    case Op::Rsqrt:
    case Op::Exp:
        return {count, 2 * count * element_bytes};
    case Op::Sigmoid: // 1 / (1 + exp(-x))
        return {4 * count, 2 * count * element_bytes};
    case Op::Silu: // x * sigmoid(x)
        return {5 * count, 2 * count * element_bytes};
    case Op::SumAll:
    case Op::SumLast:
    case Op::MeanAll:
    case Op::MeanLast: {
        const auto outputs = (op == Op::SumAll || op == Op::MeanAll) ? 1 : rows;
        const bool mean = op == Op::MeanAll || op == Op::MeanLast;
        return {mean ? count : count - outputs, (count + outputs) * element_bytes};
    }
    case Op::Matmul:
        return MatmulWorkload(rows, cols, cols, element_bytes);
    case Op::Linear: {
        const auto matrix = MatmulWorkload(rows, cols, cols, element_bytes);
        return {matrix.flops + count, matrix.bytes + cols * element_bytes};
    }
    case Op::RMSNorm:
        // 每行 K 次平方、K-1 次加法、除以 K、加 eps、rsqrt 和 2K 次缩放。
        return {4 * count + 2 * rows, (2 * count + cols) * element_bytes};
    }
    throw std::logic_error("unhandled benchmark workload");
}

} // namespace benchmark
