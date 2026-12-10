#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#ifdef ATTENTION_TEST_CUDA
#include <cuda_runtime.h>
#endif

#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/ops/attention.h"

namespace {
using namespace mtensor;

#ifdef ATTENTION_TEST_CUDA
constexpr Device kDevice = Device::kCUDA;
#else
constexpr Device kDevice = Device::kCPU;
#endif
constexpr Dtype kFloat = Dtype::kFloat32;
constexpr int kLength = 3;
constexpr int kWidth = 4;
constexpr int kHeads = 2;
constexpr int kSize = kLength * kWidth;
using Values = std::array<float, kSize>;
using InputValues = std::array<Values, 3>;
using ReferenceValues = std::array<double, kSize>;

constexpr InputValues kInputs{{
    {0.2f, 0.8f, -0.3f, 0.2f, 0.4f, 0.1f, 0.5f, 0.1f, 0.6f, -0.5f, 0.7f, -0.2f},
    {0.6f, -0.3f, 0.4f, 0.1f, -0.8f, 0.2f, 0.6f, 0.7f, 0.5f, -0.2f, -0.4f, 0.3f},
    {-0.1f, 0.2f, 0.3f, 0.7f, 0.5f, 0.4f, -0.9f, 0.3f, 0.2f, -0.7f, -0.1f, -0.3f},
}};
constexpr Values kGrad{0.3f, -0.2f, 0.5f, 0.3f, -0.7f, -0.4f,
                       0.2f, 0.5f, 0.5f, 0.8f, -0.2f, 0.3f};

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Tensor MakeTensor(const Values& values, bool strided, Dtype dtype = kFloat) {
    const Tensor contiguous = Tensor(values.data(), {kLength, kWidth}, kFloat, kDevice).to(dtype);
    if (!strided) return contiguous;
    NogradNode guard;
    Tensor view = Tensor({kWidth, kLength}, dtype, kDevice).transpose(0, 1);
    view.copy_(contiguous);
    Require(!view.is_contiguous(), "attention test must use a non-contiguous view");
    return view;
}

void ExpectNear(const Tensor& actual, const double* expected, std::size_t count,
                const char* message, double tolerance = 2e-5) {
    Require(actual.numel() == count && actual.dtype() == kFloat && actual.device() == kDevice, message);
    NogradNode guard;
    const Tensor host = actual.contiguous().to(Device::kCPU);
    const auto* values = static_cast<const float*>(host.data_ptr());
    for (std::size_t i = 0; i < count; ++i) {
        Require(std::abs(values[i] - expected[i]) <= tolerance, message);
    }
}

// 用独立的 FP64 参考计算，不调用库内 attention 或 softmax。
ReferenceValues ReferenceAttention(const InputValues& inputs) {
    const auto& [q, k, v] = inputs;
    ReferenceValues output{};
    constexpr int head_width = kWidth / kHeads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_width));
    for (int row = 0; row < kLength; ++row) {
        for (int head = 0; head < kHeads; ++head) {
            const int head_start = head * head_width;
            double weights[kLength];
            double partition = 0.0;
            for (int j = 0; j <= row; ++j) {
                double dot = 0.0;
                for (int c = head_start; c < head_start + head_width; ++c) {
                    dot += static_cast<double>(q[row * kWidth + c]) * k[j * kWidth + c];
                }
                // 固定样本的 logits 很小，FP64 参考不需要先减最大值。
                weights[j] = std::exp(dot * scale);
                partition += weights[j];
            }
            for (int j = 0; j <= row; ++j) {
                for (int c = head_start; c < head_start + head_width; ++c) {
                    output[row * kWidth + c] += weights[j] / partition * v[j * kWidth + c];
                }
            }
        }
    }
    return output;
}

double Objective(const InputValues& inputs, int cached_token_len, const Values& upstream) {
    const auto output = ReferenceAttention(inputs);
    double result = 0.0;
    for (int i = cached_token_len * kWidth; i < kSize; ++i) result += output[i] * upstream[i];
    return result;
}

void CheckAttention(int cached_token_len, Dtype dtype = kFloat, Dtype cache_dtype = kFloat) {
    InputValues samples = kInputs;
    Values grad_values = kGrad;
    if (dtype != kFloat) {
        // 二进制小数在两种半精度中都可精确表示，有限差分在同一组输入上计算。
        for (auto& matrix : samples) {
            for (float& value : matrix) value = std::round(value * 16) / 16;
        }
        for (float& value : grad_values) value = std::round(value * 16) / 16;
    }
    const double tolerance = dtype == kFloat ? 2e-5 : (dtype == Dtype::kFloat16 ? 5e-4 : 4e-3);
    const int query_len = kLength - cached_token_len;
    const int first = cached_token_len * kWidth;
    const int count = query_len * kWidth;
    std::array<Tensor, 3> inputs;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = MakeTensor(samples[i], true, dtype).narrow(0, cached_token_len, query_len);
        inputs[i].requires_grad_(true);
    }

    AttentionCache cache{
        Tensor({kWidth, kLength + 1}, cache_dtype, kDevice).transpose(0, 1),
        Tensor({kWidth, kLength + 1}, cache_dtype, kDevice).transpose(0, 1),
        cached_token_len,
    };
    if (cached_token_len > 0) {
        const Tensor history_k = MakeTensor(samples[1], false, cache_dtype).narrow(0, 0, cached_token_len);
        const Tensor history_v = MakeTensor(samples[2], false, cache_dtype).narrow(0, 0, cached_token_len);
        cache.k.narrow(0, 0, cached_token_len).copy_(history_k);
        cache.v.narrow(0, 0, cached_token_len).copy_(history_v);
        cache.k.requires_grad_(true);
        cache.v.requires_grad_(true);
    }

    Tensor output = causal_attention(inputs[0], inputs[1], inputs[2], kHeads, cache);
    Require(output.shape() == std::vector<int>{query_len, kWidth}, "attention output shape");
    const auto node = output.grad_node();
    Require(node != nullptr, "attention must build a backward node");
    const auto expected_output = ReferenceAttention(samples);
    Require(output.dtype() == dtype, "attention output dtype");
    ExpectNear(output.to(kFloat), expected_output.data() + first, count, "attention forward differs from FP64 reference", tolerance);
    const Tensor upstream = MakeTensor(grad_values, true, dtype).narrow(0, cached_token_len, query_len);
    if (cached_token_len > 0) {
        // 模拟缓存复用：反向应读到前向时的历史数据，而不是清零后的缓存。
        cache.k.zero_();
        cache.v.zero_();
    }
    std::vector<Tensor> direct_grads;
    {
        NogradNode guard;
        // 直接把非连续的上游梯度交给节点。
        direct_grads = node->backward(upstream);
    }
    output.backward(upstream);
    Require(!cache.k.has_grad() && !cache.v.has_grad(), "attention must not backpropagate into the cache");

    constexpr float epsilon = 1e-3f;
    for (std::size_t which = 0; which < inputs.size(); ++which) {
        ReferenceValues expected{};
        auto perturbed = samples;
        for (int i = first; i < kSize; ++i) {
            const float plus = samples[which][i] + epsilon;
            const float minus = samples[which][i] - epsilon;
            perturbed[which][i] = plus;
            const double a = Objective(perturbed, cached_token_len, grad_values);
            perturbed[which][i] = minus;
            const double b = Objective(perturbed, cached_token_len, grad_values);
            perturbed[which][i] = samples[which][i];
            expected[i - first] = (a - b) / (static_cast<double>(plus) - minus);
        }
        Require(inputs[which].grad().dtype() == dtype && direct_grads.at(which).dtype() == dtype, "attention gradient dtype");
        ExpectNear(inputs[which].grad().to(kFloat), expected.data(), count, "attention backward differs from finite difference", tolerance);
        ExpectNear(direct_grads.at(which).to(kFloat), expected.data(), count, "attention backward with strided upstream", tolerance);
    }

    inputs[0].zero_();
    bool rejected = false;
    try { output.backward(upstream); } catch (const std::logic_error&) { rejected = true; }
    Require(rejected, "attention backward must reject input modified after forward");
}

void CheckFutureMask() {
    NogradNode guard;
    auto inputs = kInputs;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int i = (kLength - 1) * kWidth; i < kSize; ++i) {
        inputs[1][i] = nan;
        inputs[2][i] = nan;
    }
    AttentionCache cache{
        Tensor({kLength, kWidth}, kFloat, kDevice),
        Tensor({kLength, kWidth}, kFloat, kDevice),
        0,
    };
    const Tensor output = causal_attention(MakeTensor(inputs[0], false), MakeTensor(inputs[1], false),
                                           MakeTensor(inputs[2], false), kHeads, cache);
    const Tensor prefix = output.narrow(0, 0, kLength - 1);
    const auto expected = ReferenceAttention(kInputs);
    ExpectNear(prefix, expected.data(), (kLength - 1) * kWidth, "attention read a future key or value");
    Require(!output.grad_node(), "attention built a graph under no-grad");
}

}  // namespace

int main() {
    try {
#ifdef ATTENTION_TEST_CUDA
        int devices = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && devices == 0)) return 77;
        Require(status == cudaSuccess, "cudaGetDeviceCount failed");
#endif
        CheckAttention(0);
        CheckAttention(1);
        CheckAttention(kLength - 1);
        for (Dtype dtype : {Dtype::kFloat16, Dtype::kBFloat16}) {
            CheckAttention(0, dtype);
            CheckAttention(1, dtype, dtype);
            CheckAttention(1, dtype, kFloat);
        }
        CheckFutureMask();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
