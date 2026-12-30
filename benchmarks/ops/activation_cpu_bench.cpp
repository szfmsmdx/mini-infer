#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_common.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/elementwise.h"
#include "utils/timing.h"

namespace {
using namespace mtensor;

struct Options {
    int rows = 1, cols = 576;
    int samples = 31, warmups = 4, threads = 0, inputs = 1;
    std::string op = "all";
};

Options ParseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--op") {
            if (value != "silu" && value != "swiglu" && value != "all") {
                throw std::invalid_argument("--op expects silu, swiglu or all");
            }
            options.op = value;
            continue;
        }
        std::size_t consumed = 0;
        const int number = std::stoi(value, &consumed);
        if (consumed != value.size() || number <= 0) {
            throw std::invalid_argument("numeric options must be positive integers");
        }
        if (key == "--rows")
            options.rows = number;
        else if (key == "--cols")
            options.cols = number;
        else if (key == "--samples")
            options.samples = number;
        else if (key == "--warmups")
            options.warmups = number;
        else if (key == "--threads")
            options.threads = number;
        else if (key == "--inputs")
            options.inputs = number;
        else
            throw std::invalid_argument("unknown option: " + key);
    }
    return options;
}

Tensor RandomInput(std::mt19937& rng, const Options& options) {
    Tensor input({options.rows, options.cols}, Dtype::kBFloat16);
    std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
    auto* values = static_cast<BFloat16*>(input.data_ptr());
    const auto count = input.numel();
    for (std::size_t i = 0; i < count; ++i) values[i] = BFloat16(distribution(rng));
    return input;
}

void RunCase(const Options& options, const std::string& op, const std::vector<Tensor>& gates, const Tensor& up) {
    const bool fused = op == "swiglu";
    const auto forward = [&](const Tensor& gate) { return fused ? swiglu(gate, up) : silu(gate); };
    for (int i = 0; i < options.inputs; ++i) {
        const auto& gate = gates[i];
        // SwiGLU 的 SiLU 中间值必须先舍入到 BF16，不能用一次舍入的融合公式替代。
        const auto expected = fused ? mul(silu(gate), up) : silu(gate.to(Dtype::kFloat32)).to(Dtype::kBFloat16);
        const auto actual = forward(gate);
        if (actual.dtype() != expected.dtype() || actual.shape() != expected.shape() ||
            std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) != 0) {
            throw std::runtime_error(op + " output mismatch for gate " + std::to_string(i));
        }
    }

    const auto run = [&] {
        for (const auto& gate : gates) forward(gate);
    };
    for (int i = 0; i < options.warmups; ++i) run();
    std::vector<double> samples(options.samples);
    for (double& sample : samples) sample = TimeMs(run) / gates.size();
    std::cout << op << ',' << options.rows << ',' << options.cols << ",bfloat16,"
              << benchmark::Mean(samples) << ',' << benchmark::Median(samples) << ",pass\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = ParseOptions(argc, argv);
        const int threads = benchmark::ConfigureCpuThreads(options.threads);
        NoGradGuard guard;
        std::mt19937 rng(42);
        std::vector<Tensor> gates{RandomInput(rng, options)};
        const auto up = RandomInput(rng, options);
        for (int i = 1; i < options.inputs; ++i) gates.push_back(RandomInput(rng, options));
        // 只轮换 gate，up 保持不变。重复整轮输入以摊薄微秒级算子的计时开销。
        while (gates.size() < 128) {
            for (int i = 0; i < options.inputs; ++i) gates.push_back(gates[i]);
        }

        std::cout << std::fixed << std::setprecision(9)
                  << "# backend=cpu scope=cpu_activation dtype=bfloat16\n"
                  << "# includes=output_allocation,compute,cleanup\n"
                  << "# mini_threads=" << threads << " threads_scope=budget\n"
                  << "# gate_inputs=" << options.inputs << " calls_per_sample=" << gates.size() << '\n'
                  << "# mini_revision=" << BENCH_MINI_REVISION << " config=" << BENCH_BUILD_CONFIG << '\n'
#ifdef _MSC_VER
                  << "# compiler=MSVC " << _MSC_VER << '\n'
#else
                  << "# compiler=" << __VERSION__ << '\n'
#endif
                  << "# warmups=" << options.warmups << " samples=" << options.samples << " seed=42\n"
                  << "op,rows,cols,dtype,mini_mean_ms,mini_median_ms,status\n";
        if (options.op != "swiglu") RunCase(options, "silu", gates, up);
        if (options.op != "silu") RunCase(options, "swiglu", gates, up);
    } catch (const std::exception& error) {
        std::cerr << "activation benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
