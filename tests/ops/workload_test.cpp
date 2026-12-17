#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_common.h"
#include "cases.h"
#include "mini_infer/core/autograd/autograd.h"

namespace {
using benchmark::Op;

void Check(Op op, std::uint64_t flops, std::uint64_t bytes) {
    const auto work = benchmark::EstimateWorkload(op, 2, 3, sizeof(float));
    if (work.flops != flops || work.bytes != bytes) {
        throw std::runtime_error("unexpected workload for op " + std::to_string(static_cast<int>(op)));
    }
}

void CheckForwardCases() {
    using namespace mtensor;
    NoGradGuard no_grad;
    for (const auto& [op, name] : benchmark::kOperators) {
        const benchmark::HostInputs inputs(op, 2, 3, 4);
        std::vector<int> shape{2, 3};
        if (op == Op::SumAll || op == Op::MeanAll) shape.clear();
        if (op == Op::SumLast || op == Op::MeanLast) shape = {2, 1};
        if (op == Op::Matmul || op == Op::Linear) shape = {2, 4};
        for (const auto dtype : {Dtype::kFloat32, Dtype::kBFloat16}) {
            benchmark::ForwardCase forward(inputs, Device::kCPU, dtype);
            const auto output = forward();
            if (output.shape() != shape || output.dtype() != dtype) {
                throw std::runtime_error(std::string("unexpected forward shape or dtype: ") + name);
            }
        }
    }
}
} // namespace

int main() {
    try {
        CheckForwardCases();
        for (Op op : {Op::Add, Op::Sub, Op::Mul, Op::Div}) Check(op, 6, 72);
        for (Op op : {Op::Neg, Op::Sqrt, Op::Rsqrt, Op::Exp}) Check(op, 6, 48);
        Check(Op::Sigmoid, 24, 48);
        Check(Op::Silu, 30, 48);
        Check(Op::SumAll, 5, 28);
        Check(Op::SumLast, 4, 32);
        Check(Op::MeanAll, 6, 28);
        Check(Op::MeanLast, 6, 32);
        Check(Op::Matmul, 36, 84);
        Check(Op::Linear, 42, 96);
        Check(Op::RMSNorm, 28, 60);

        const auto matrix = benchmark::MatmulWorkload(2, 3, 4, 2);
        if (matrix.flops != 48 || matrix.bytes != 52) throw std::runtime_error("non-square matmul");
        const benchmark::Workload work{1000000000, 2000000};
        if (benchmark::WorkloadFields(work, ',', 1, 2) != "1000000000,2000000,500,1,0.5,2,1") {
            throw std::runtime_error("rates for 1 ms and 2 ms");
        }
        if (benchmark::WorkloadFields(work, ',') != "1000000000,2000000,500,,,,") {
            throw std::runtime_error("missing timings must leave rates empty");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
