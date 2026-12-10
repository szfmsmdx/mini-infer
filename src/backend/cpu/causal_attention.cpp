#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"
#include "backend/dispatch.h"
#include "mini_infer/inference/model_input.h"

namespace mtensor {
namespace {

float ReadMatrix(const Tensor& x, int row, int col) {
    const auto* data = static_cast<const float*>(x.data_ptr());
    return data[static_cast<std::size_t>(row) * x.stride()[0] +
                static_cast<std::size_t>(col) * x.stride()[1]];
}

}  // namespace

void CausalAttentionCPU(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                        Tensor& prob, Tensor& output) {
    /*
    q, k, v:          [S_q, D]
    k_cache, v_cache:  [S_max, D]
    prob:             [H, S_q, S_kv]
    output:           [S_q, D]

    S_q: 本轮 token 数；S_max: 缓存容量；S_kv = cached_token_len + S_q。
    H: 注意力头数；D: 总通道数（每头 D / H）。
    B 是 batch 大小，L 是层数。这里一次算一条序列，只接收 [L, S_max, D] 中本层的缓存。
    */
    const int query_len = q.size(0);
    const int total_kv_len = cached_token_len + query_len;
    const int channels = q.size(1);
    const int head_width = channels / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    auto* prob_data = static_cast<float*>(prob.data_ptr());
    auto* result = static_cast<float*>(output.data_ptr());
    std::fill(prob_data, prob_data + prob.numel(), 0.0f);

    for (int head = 0; head < heads; ++head) {
        const int head_start = head * head_width;
        const int kv_start = (head / (channels / k.size(1))) * head_width;
        for (int row = 0; row < query_len; ++row) {
            const int visible_kv_len = cached_token_len + row + 1;
            float* prob_row = prob_data +
                              (static_cast<std::size_t>(head) * query_len + row) * total_kv_len;

            // 注意力得分：先读缓存里的 K，再读本轮截至当前位置的 K。
            float maximum = -std::numeric_limits<float>::infinity();
            for (int key = 0; key < visible_kv_len; ++key) {
                const bool from_cache = key < cached_token_len;
                const Tensor& keys = from_cache ? k_cache : k;
                const int key_row = from_cache ? key : key - cached_token_len;
                float dot = 0.0f;
                for (int col = 0; col < head_width; ++col) {
                    dot += ReadMatrix(q, row, head_start + col) *
                           ReadMatrix(keys, key_row, kv_start + col);
                }
                prob_row[key] = dot * scale;
                maximum = std::max(maximum, prob_row[key]);
            }

            // Softmax：只归一化可见位置，被 mask 的列保持为 0。
            float denominator = 0.0f;
            for (int key = 0; key < visible_kv_len; ++key) {
                prob_row[key] = std::exp(prob_row[key] - maximum);
                denominator += prob_row[key];
            }
            for (int key = 0; key < visible_kv_len; ++key) {
                prob_row[key] /= denominator;
            }

            // 输出：用 softmax 权重对历史和本轮的 V 加权求和。
            float* output_row = result + static_cast<std::size_t>(row) * channels + head_start;
            std::fill(output_row, output_row + head_width, 0.0f);
            for (int key = 0; key < visible_kv_len; ++key) {
                const bool from_cache = key < cached_token_len;
                const Tensor& values = from_cache ? v_cache : v;
                const int value_row = from_cache ? key : key - cached_token_len;
                for (int col = 0; col < head_width; ++col) {
                    output_row[col] += prob_row[key] * ReadMatrix(values, value_row, kv_start + col);
                }
            }
        }
    }
}

void CausalAttentionGradCPU(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                            const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                            const Tensor& prob, const Tensor& output_grad,
                            Tensor& dq, Tensor& dk, Tensor& dv) {
    /*
    q, k, v, output_grad:  [S_q, D]
    dq, dk, dv:            [S_q, D]
    k_cache, v_cache:      [S_hist, D]（前向保存的历史前缀）
    prob:                  [H, S_q, S_kv]，S_kv = S_hist + S_q
    */
    const int query_len = q.size(0);
    const int total_kv_len = cached_token_len + query_len;
    const int channels = q.size(1);
    const int head_width = channels / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    const auto* prob_data = static_cast<const float*>(prob.data_ptr());
    auto* dq_data = static_cast<float*>(dq.data_ptr());
    auto* dk_data = static_cast<float*>(dk.data_ptr());
    auto* dv_data = static_cast<float*>(dv.data_ptr());
    std::fill(dq_data, dq_data + dq.numel(), 0.0f);
    std::vector<float> prob_grad(total_kv_len);

    for (int head = 0; head < heads; ++head) {
        const int head_start = head * head_width;
        const int kv_start = (head / (channels / k.size(1))) * head_width;
        for (int row = 0; row < query_len; ++row) {
            const int visible_kv_len = cached_token_len + row + 1;
            const float* prob_row = prob_data +
                                    (static_cast<std::size_t>(head) * query_len + row) * total_kv_len;

            // V 加权求和的反向：dP = dOutput · V，同时累加 Softmax 所需的 sum(P * dP)。
            float weighted_prob_grad = 0.0f;
            for (int key = 0; key < visible_kv_len; ++key) {
                const bool from_cache = key < cached_token_len;
                const Tensor& values = from_cache ? v_cache : v;
                const int value_row = from_cache ? key : key - cached_token_len;
                float dot = 0.0f;
                for (int col = 0; col < head_width; ++col) {
                    dot += ReadMatrix(output_grad, row, head_start + col) *
                           ReadMatrix(values, value_row, kv_start + col);
                }
                prob_grad[key] = dot;
                weighted_prob_grad += prob_row[key] * dot;
            }

            // Softmax 和点积的反向：所有可见 K 都参与 dQ。
            float* dq_row = dq_data + static_cast<std::size_t>(row) * channels + head_start;
            for (int key = 0; key < visible_kv_len; ++key) {
                const bool from_cache = key < cached_token_len;
                const Tensor& keys = from_cache ? k_cache : k;
                const int key_row = from_cache ? key : key - cached_token_len;
                const float weight = prob_row[key];
                const float dot_grad = (weight * scale) * (prob_grad[key] - weighted_prob_grad);
                for (int col = 0; col < head_width; ++col) {
                    dq_row[col] += dot_grad * ReadMatrix(keys, key_row, kv_start + col);
                }

                // 历史 KV 当作常量，只把梯度写回本轮的 K/V 行。
                if (from_cache) continue;
                const std::size_t kv_offset = static_cast<std::size_t>(key_row) * k.size(1) + kv_start;
                for (int col = 0; col < head_width; ++col) {
                    dk_data[kv_offset + col] += dot_grad * ReadMatrix(q, row, head_start + col);
                    dv_data[kv_offset + col] += weight * ReadMatrix(output_grad, row, head_start + col);
                }
            }
        }
    }
}

void PagedCausalAttentionCPU(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                             const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                             Tensor& output) {
    const auto& batches = input.batches();
    const auto& cu_seqlens_q = input.cu_seqlens_q();
    const auto channels = static_cast<std::size_t>(q.size(1));
    const auto head_width = channels / heads;
    const auto kv_channels = static_cast<std::size_t>(k.size(1));
    const auto group_size = channels / kv_channels;
    const auto value_offset = block_size * kv_channels;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    const auto* queries = static_cast<const float*>(q.data_ptr());
    const auto* keys = static_cast<const float*>(k.data_ptr());
    const auto* values = static_cast<const float*>(v.data_ptr());
    auto* result = static_cast<float*>(output.data_ptr());

    std::size_t max_kv_len = 0;
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto query_len = static_cast<std::size_t>(cu_seqlens_q[i + 1] - cu_seqlens_q[i]);
        max_kv_len = std::max(max_kv_len, batches[i].kv_len() + query_len);
    }
    Tensor score_row({static_cast<int>(max_kv_len)}, Dtype::kFloat32, Device::kCPU);
    auto* scores = static_cast<float*>(score_row.data_ptr()); // 只复用一行，不存整张注意力矩阵。
    if (input.profile_block_size()) {
        std::fill_n(result, output.numel(), 0.0f);
        return;
    }

    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto kv_len = batches[i].kv_len();
        const auto& block_addresses = batches[i].block_addresses();
        const auto start = static_cast<std::size_t>(cu_seqlens_q[i]);
        const auto query_len = static_cast<std::size_t>(cu_seqlens_q[i + 1]) - start;
        const auto key_at = [&](std::size_t pos) {
            return block_addresses[pos / block_size] + layer_offset + (pos % block_size) * kv_channels;
        };

        for (std::size_t row = 0; row < query_len; ++row) {
            auto* key_row = key_at(kv_len + row);
            std::copy_n(keys + (start + row) * kv_channels, kv_channels, key_row);
            std::copy_n(values + (start + row) * kv_channels, kv_channels, key_row + value_offset);
        }

        for (std::size_t row = 0; row < query_len; ++row) {
            const auto visible = kv_len + row + 1;
            for (int head = 0; head < heads; ++head) {
                const auto offset = (start + row) * channels + head * head_width;
                const auto kv_offset = (head / group_size) * head_width;
                const auto* query = queries + offset;
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t pos = 0; pos < visible; ++pos) {
                    const auto* key = key_at(pos) + kv_offset;
                    float dot = 0.0f;
                    for (std::size_t col = 0; col < head_width; ++col) dot += query[col] * key[col];
                    scores[pos] = dot * scale;
                    maximum = std::max(maximum, scores[pos]);
                }

                float denominator = 0.0f;
                for (std::size_t pos = 0; pos < visible; ++pos) {
                    scores[pos] = std::exp(scores[pos] - maximum);
                    denominator += scores[pos];
                }
                auto* out = result + offset;
                std::fill_n(out, head_width, 0.0f);
                for (std::size_t pos = 0; pos < visible; ++pos) {
                    const auto* value = key_at(pos) + value_offset + kv_offset;
                    const float weight = scores[pos] / denominator;
                    for (std::size_t col = 0; col < head_width; ++col) out[col] += weight * value[col];
                }
            }
        }
    }
}

}  // namespace mtensor
