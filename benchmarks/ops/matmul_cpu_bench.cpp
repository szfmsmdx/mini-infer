#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include "bench_common.h"
#include "core/runtime/cpu_info.h"
#include "ops/matmul/kernels.h"
#include "ops/matmul/linear_weight.h"
#include "mini_infer/core/tensor/tensor.h"
#include "utils/timing.h"

namespace {
using namespace mtensor;

struct Options {
    int m = 0, k = 1024, n = 1024;
    int samples = 10, warmups = 3, threads = 0;
    Dtype dtype = Dtype::kFloat32;
    bool same_output = false;
    bool weight_packing = false;
    std::string layout = "both";
    bool csv = false;
};

Options ParseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--dtype") {
            if (value == "bf16")
                options.dtype = Dtype::kBFloat16;
            else if (value == "f16")
                options.dtype = Dtype::kFloat16;
            else if (value == "f32")
                options.dtype = Dtype::kFloat32;
            else
                throw std::invalid_argument("--dtype expects f32, bf16 or f16");
        } else if (key == "--weight-packing") {
            if (value != "on" && value != "off") throw std::invalid_argument("--weight-packing expects on or off");
            options.weight_packing = value == "on";
        } else if (key == "--output-dtype") {
            if (value != "same" && value != "f32") throw std::invalid_argument("--output-dtype expects f32 or same");
            options.same_output = value == "same";
        } else if (key == "--layout") {
            if (value != "weight.T" && value != "row-major" && value != "both") {
                throw std::invalid_argument("--layout expects weight.T, row-major or both");
            }
            options.layout = value;
        } else if (key == "--output") {
            if (value != "csv") throw std::invalid_argument("--output expects csv");
            options.csv = true;
        } else {
            std::size_t consumed = 0;
            const int number = std::stoi(value, &consumed);
            if (consumed != value.size() || number <= 0) {
                throw std::invalid_argument("numeric options must be positive integers");
            }
            if (key == "--samples")
                options.samples = number;
            else if (key == "--warmups")
                options.warmups = number;
            else if (key == "--m")
                options.m = number;
            else if (key == "--k")
                options.k = number;
            else if (key == "--n")
                options.n = number;
            else if (key == "--threads")
                options.threads = number;
            else
                throw std::invalid_argument("unknown option: " + key);
        }
    }
    if (options.threads > GGML_MAX_N_THREADS) throw std::invalid_argument("too many ggml threads");
    return options;
}

double CheckOutput(const Tensor& output, const ggml_tensor* result) {
    if (ggml_nbytes(result) != output.nbytes() || result->ne[0] != output.size(1) || result->ne[1] != output.size(0)) {
        throw std::runtime_error("ggml output shape or storage size differs");
    }
    const Tensor actual = output.to(Dtype::kFloat32);
    const Tensor expected = Tensor(result->data, output.shape(), output.dtype()).to(Dtype::kFloat32);
    const auto* values = static_cast<const float*>(actual.data_ptr());
    const auto* reference = static_cast<const float*>(expected.data_ptr());
    // 两侧 FP32 累加顺序不同，最终恰好跨越半精度舍入边界时允许相邻的两个值。
    double rtol = 1e-5;
    if (output.dtype() == Dtype::kBFloat16) rtol += 1.0 / 128;
    if (output.dtype() == Dtype::kFloat16) rtol += 1.0 / 1024;
    double max_error = 0;
    for (std::size_t i = 0; i < output.numel(); ++i) {
        const double error = std::abs(static_cast<double>(values[i]) - reference[i]);
        if (!std::isfinite(values[i]) || !std::isfinite(reference[i]) || error > 2e-4 + rtol * std::abs(reference[i])) {
            throw std::runtime_error("mini-infer and ggml outputs differ at element " + std::to_string(i));
        }
        max_error = std::max(max_error, error);
    }
    return max_error;
}

void RunCase(int m, bool transposed_weight, const Options& options) {
    const int k = options.k, n = options.n;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> input(static_cast<std::size_t>(m) * k), weight(static_cast<std::size_t>(k) * n);
    for (auto& value : input) value = distribution(rng);
    // 两种布局使用相同的逻辑 B，转换一次后两端读取同一份权重位模式。
    for (std::size_t p = 0; p < static_cast<std::size_t>(k); ++p) {
        for (int j = 0; j < n; ++j) {
            weight[transposed_weight ? static_cast<std::size_t>(j) * k + p : p * n + j] = distribution(rng);
        }
    }

    const Tensor a = Tensor(input.data(), {m, k}, Dtype::kFloat32).to(options.dtype);
    const Tensor weights = Tensor(weight.data(), {transposed_weight ? n : k, transposed_weight ? k : n},
                                  Dtype::kFloat32)
                               .to(options.dtype);
    const Tensor b = transposed_weight ? weights.transpose(0, 1) : weights;
    Tensor c({m, n}, options.same_output ? options.dtype : Dtype::kFloat32);

    // 按图中实际张量分配存储，词表投影的权重可能远大于常规全连接层。
    const auto bytes = 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({bytes, nullptr, true}), ggml_free);
    if (!ctx) throw std::runtime_error("ggml_init failed");
    const auto type = options.dtype == Dtype::kBFloat16 ? GGML_TYPE_BF16 : options.dtype == Dtype::kFloat16 ? GGML_TYPE_F16
                                                                                                            : GGML_TYPE_F32;
    auto* lhs = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto* rhs = ggml_new_tensor_2d(ctx.get(), type, weights.size(1), weights.size(0));
    // 行主序 B 的连续化和低精度输出的舍入在 ggml 图中，均计入耗时。
    auto* ggml_weight = transposed_weight ? rhs : ggml_cont(ctx.get(), ggml_transpose(ctx.get(), rhs));
    auto* result = ggml_mul_mat(ctx.get(), ggml_weight, lhs);
    if (c.dtype() != Dtype::kFloat32) result = ggml_cast(ctx.get(), result, type);
    auto* graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()), ggml_backend_buffer_free);
    if (!buffer) throw std::runtime_error("ggml CPU buffer allocation failed");
    std::memcpy(lhs->data, a.data_ptr(), a.nbytes());
    std::memcpy(rhs->data, weights.data_ptr(), weights.nbytes());
    auto thread_params = ggml_threadpool_params_default(options.threads ? options.threads : GGML_DEFAULT_N_THREADS);
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> threadpool(
        ggml_threadpool_new(&thread_params), ggml_threadpool_free);
    if (!threadpool) throw std::runtime_error("ggml_threadpool_new failed");
    auto plan = ggml_graph_plan(graph, 0, threadpool.get());
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    Tensor packed;
    double pack_ms = 0;
    if (options.weight_packing && transposed_weight && c.dtype() == Dtype::kBFloat16) {
        packed = Tensor(weights.shape(), weights.dtype());
        const auto [supported, elapsed_ms] = TimeMs(try_pack_linear_weight, weights.data_ptr(), packed);
        pack_ms = elapsed_ms;
        if (!supported) packed = Tensor();
    }
    const auto run_mini = [&] {
        if (packed.empty())
            MatmulCPU(a, b, c);
        else
            PackedMatmulCPU(a, packed, c);
    };
    const auto run_ggml = [&] {
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) throw std::runtime_error("ggml graph compute failed");
    };
    benchmark::Warmup(run_mini, run_ggml, options.warmups);
    double max_error = CheckOutput(c, result);
    std::vector<double> mini(options.samples), ggml(options.samples);
    benchmark::MeasureAlternating(run_mini, run_ggml, mini, ggml);
    max_error = std::max(max_error, CheckOutput(c, result));
    const double mini_mean = benchmark::Mean(mini);
    const double ggml_mean = benchmark::Mean(ggml);
    const benchmark::Workload workload{2ULL * m * k * n, a.nbytes() + weights.nbytes() + c.nbytes()};
    const char* layout = transposed_weight ? "weight.T" : "row-major";
    if (options.csv) {
        std::cout << m << ',' << k << ',' << n << ',' << layout << ',' << dtype_name(a.dtype()) << ','
                  << dtype_name(c.dtype()) << ',' << mini_mean << ',' << ggml_mean << ','
                  << benchmark::Median(mini) << ',' << benchmark::Median(ggml) << ','
                  << mini_mean / ggml_mean << ',' << max_error << ",pass,"
                  << benchmark::WorkloadFields(workload, ',', mini_mean, ggml_mean);
        if (options.weight_packing) std::cout << ',' << pack_ms << ',' << packed.nbytes();
        std::cout << '\n';
        return;
    }
    std::cout << m << '\t' << k << '\t' << n << '\t' << layout << '\t'
              << mini_mean << '\t' << ggml_mean << '\t'
              << benchmark::Median(mini) << '\t' << benchmark::Median(ggml) << '\t'
              << workload.flops / (mini_mean * 1e6) << '\t' << workload.flops / (ggml_mean * 1e6) << '\t'
              << mini_mean / ggml_mean << '\t'
              << benchmark::WorkloadFields(workload, '\t', mini_mean, ggml_mean);
    if (options.weight_packing) std::cout << '\t' << pack_ms << '\t' << packed.nbytes();
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = ParseOptions(argc, argv);
        const int threads = benchmark::ConfigureCpuThreads(options.threads);
        const int ggml_threads = options.threads ? options.threads : GGML_DEFAULT_N_THREADS;
        const auto output = options.same_output ? options.dtype : Dtype::kFloat32;
        if (options.csv) {
            const auto cpu = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
            bool mini_avx2 = false;
#ifdef MINI_INFER_X86_AVX2
            mini_avx2 = mtensor::cpu::HasAVX2();
#endif
            std::cout << std::fixed << std::setprecision(6)
                      << "# backend=" << ggml_backend_dev_description(cpu) << '\n'
                      << "# scope=cpu_matmul dtype=" << dtype_name(options.dtype) << " output_dtype=" << dtype_name(output) << '\n'
                      << "# includes=compute,ggml_layout_and_output_conversion_if_needed\n"
                      << "# mini_threads=" << threads << " ggml_threads=" << ggml_threads << " threads_scope=budget"
                      << " mini_AVX2=" << mini_avx2 << " ggml_AVX2=" << ggml_cpu_has_avx2() << " ggml_FMA=" << ggml_cpu_has_fma() << '\n'
                      << "# ggml_revision=" << BENCH_GGML_REVISION << '\n'
                      << "# mini_revision=" << BENCH_MINI_REVISION << " config=" << BENCH_BUILD_CONFIG << '\n'
#ifdef _MSC_VER
                      << "# compiler=MSVC " << _MSC_VER << '\n'
#else
                      << "# compiler=" << __VERSION__ << '\n'
#endif
                      << "# warmups=" << options.warmups << " samples=" << options.samples
                      << " alternating_order=true seed=42\n"
                      << "m,k,n,layout,dtype,output_dtype,mini_mean_ms,ggml_mean_ms,mini_median_ms,ggml_median_ms,"
                         "mini_over_ggml,max_abs_error,status,"
                      << benchmark::WorkloadHeader(',')
                      << (options.weight_packing ? ",weight_pack_ms,packed_weight_bytes" : "") << '\n';
        } else {
            std::cout << std::fixed << std::setprecision(4)
                      << dtype_name(options.dtype) << " CPU, output=" << dtype_name(output)
                      << ", thread budgets: mini-infer=" << threads << " ggml=" << ggml_threads << ", "
                      << options.warmups << " warmups, " << options.samples
                      << " timed runs per backend, rates use mean time and logical I/O bytes\n"
                      << "M\tK\tN\tB layout\tmini mean ms\tggml mean ms\t"
                         "mini median ms\tggml median ms\tmini GFLOP/s\tggml GFLOP/s\tmini/ggml\t"
                      << benchmark::WorkloadHeader('\t')
                      << (options.weight_packing ? "\tweight_pack_ms\tpacked_weight_bytes" : "") << '\n';
        }
        const auto rows = options.m ? std::vector<int>{options.m} : std::vector<int>{1, 32, 128};
        for (int m : rows) {
            if (options.layout != "weight.T") RunCase(m, false, options);
            if (options.layout != "row-major") RunCase(m, true, options);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
