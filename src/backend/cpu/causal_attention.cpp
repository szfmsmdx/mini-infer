#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/dispatch.h"
#include "mini_infer/inference/model_input.h"

namespace mtensor {
namespace {

template <typename T>
float ReadMatrix(const Tensor& x, int row, int col) {
    const auto* data = static_cast<const T*>(x.data_ptr());
    return static_cast<float>(data[static_cast<std::size_t>(row) * x.stride()[0] +
                                   static_cast<std::size_t>(col) * x.stride()[1]]);
}

template <typename T, typename CacheT>
float ReadKV(const Tensor& current, const Tensor& cache, int history, int pos, int col) {
    return pos < history ? ReadMatrix<CacheT>(cache, pos, col) : ReadMatrix<T>(current, pos - history, col);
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
    std::fill(prob_data, prob_data + prob.numel(), 0.0f);

    DispatchAttentionDtypes(q.dtype(), k_cache.dtype(), [&](auto input_tag, auto cache_tag) {
        using T = typename decltype(input_tag)::type;
        using CacheT = typename decltype(cache_tag)::type;
        auto* result = static_cast<T*>(output.data_ptr());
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
                    float dot = 0.0f;
                    for (int col = 0; col < head_width; ++col) {
                        dot += ReadMatrix<T>(q, row, head_start + col) *
                               ReadKV<T, CacheT>(k, k_cache, cached_token_len, key, kv_start + col);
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
                auto* output_row = result + static_cast<std::size_t>(row) * channels + head_start;
                for (int col = 0; col < head_width; ++col) {
                    float sum = 0;
                    for (int key = 0; key < visible_kv_len; ++key) {
                        sum += prob_row[key] * ReadKV<T, CacheT>(v, v_cache, cached_token_len, key, kv_start + col);
                    }
                    output_row[col] = static_cast<T>(sum);
                }
            }
        }
    });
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
    // 同一 KV 头的多个 Q 头共享 K/V 梯度，按 KV 头复用 FP32 累加缓冲区。
    const int group_size = channels / k.size(1);
    const auto kv_head_elements = static_cast<std::size_t>(query_len) * head_width;
    std::vector<float> dk_head(kv_head_elements), dv_head(kv_head_elements);
    std::vector<float> dp(total_kv_len), dq_row(head_width);
    DispatchAttentionDtypes(q.dtype(), k_cache.dtype(), [&](auto input_tag, auto cache_tag) {
        using T = typename decltype(input_tag)::type;
        using CacheT = typename decltype(cache_tag)::type;
        auto* dq_data = static_cast<T*>(dq.data_ptr());
        auto* dk_data = static_cast<T*>(dk.data_ptr());
        auto* dv_data = static_cast<T*>(dv.data_ptr());
        for (int kv_head = 0; kv_head < heads / group_size; ++kv_head) {
            const int kv_col = kv_head * head_width;
            std::fill(dk_head.begin(), dk_head.end(), 0.0f);
            std::fill(dv_head.begin(), dv_head.end(), 0.0f);
            for (int head = kv_head * group_size; head < (kv_head + 1) * group_size; ++head) {
                const int q_col = head * head_width;
                for (int row = 0; row < query_len; ++row) {
                    const int visible = cached_token_len + row + 1;
                    const auto* p = prob_data + (static_cast<std::size_t>(head) * query_len + row) * total_kv_len;
                    float weighted_dp = 0;
                    for (int key = 0; key < visible; ++key) {
                        float dot = 0;
                        for (int col = 0; col < head_width; ++col) {
                            dot += ReadMatrix<T>(output_grad, row, q_col + col) *
                                   ReadKV<T, CacheT>(v, v_cache, cached_token_len, key, kv_col + col);
                        }
                        dp[key] = dot;
                        weighted_dp += p[key] * dot;
                    }
                    std::fill(dq_row.begin(), dq_row.end(), 0.0f);
                    for (int key = 0; key < visible; ++key) {
                        const float ds = scale * p[key] * (dp[key] - weighted_dp);
                        for (int col = 0; col < head_width; ++col) {
                            dq_row[col] += ds * ReadKV<T, CacheT>(k, k_cache, cached_token_len, key, kv_col + col);
                        }
                        if (key < cached_token_len) continue;
                        const auto offset = static_cast<std::size_t>(key - cached_token_len) * head_width;
                        for (int col = 0; col < head_width; ++col) {
                            dk_head[offset + col] += ds * ReadMatrix<T>(q, row, q_col + col);
                            dv_head[offset + col] += p[key] * ReadMatrix<T>(output_grad, row, q_col + col);
                        }
                    }
                    auto* out = dq_data + static_cast<std::size_t>(row) * channels + q_col;
                    for (int col = 0; col < head_width; ++col) out[col] = static_cast<T>(dq_row[col]);
                }
            }
            for (int row = 0; row < query_len; ++row) {
                const auto src = static_cast<std::size_t>(row) * head_width;
                const auto dst = static_cast<std::size_t>(row) * k.size(1) + kv_col;
                for (int col = 0; col < head_width; ++col) {
                    dk_data[dst + col] = static_cast<T>(dk_head[src + col]);
                    dv_data[dst + col] = static_cast<T>(dv_head[src + col]);
                }
            }
        }
    });
}

void PagedCausalAttentionCPU(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                             const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                             Tensor& output) {
    const auto& rows = input.block_queries();
    const auto& blocks = input.block_addresses();
    const auto channels = static_cast<std::size_t>(q.size(1));
    const auto head_width = channels / heads;
    const auto kv_channels = static_cast<std::size_t>(k.size(1));
    const auto group_size = channels / kv_channels;
    const auto value_offset = block_size * kv_channels;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    auto* result = static_cast<float*>(output.data_ptr());

    std::size_t max_kv_len = 0;
    for (const auto& batch : input.batches()) {
        max_kv_len = std::max(max_kv_len, batch.kv_len() + batch.num_input_tokens());
    }
    const auto jobs = static_cast<std::ptrdiff_t>(q.size(0)) * heads;
    int threads = 1;
#if defined(_OPENMP) && __has_include(<omp.h>)
    // 按实际可见的 QK 点积估算工作量，短上下文的小批 decode 直接串行。
    std::size_t pairs = 0;
    for (const auto& row : rows) pairs += row.position + 1;
    if (pairs * channels >= 32768) {
        threads = static_cast<int>(std::min<std::ptrdiff_t>({jobs, 8, omp_get_max_threads()}));
    }
#endif
    // 每个线程复用一行分数，试跑也按相同大小预留临时空间。
    Tensor score_rows({threads, static_cast<int>(max_kv_len)}, Dtype::kFloat32, Device::kCPU);
    auto* scratch = static_cast<float*>(score_rows.data_ptr());
    if (input.profile_block_size()) {
        std::fill_n(result, output.numel(), 0.0f);
        return;
    }

    DispatchFloatingDtypes(q.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* queries = static_cast<const T*>(q.data_ptr());
        const auto* keys = static_cast<const T*>(k.data_ptr());
        const auto* values = static_cast<const T*>(v.data_ptr());

        const auto key_at = [&](const BlockQuery& row, std::size_t pos) {
            return blocks[row.block_start + pos / block_size] + layer_offset + (pos % block_size) * kv_channels;
        };

        // 同批后续请求可能读取前序 prefill 刚写满的块，先写完全部 KV 再并行读。
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto* key = key_at(rows[i], rows[i].position);
            const auto src = i * kv_channels;
            for (std::size_t col = 0; col < kv_channels; ++col) {
                key[col] = static_cast<float>(keys[src + col]);
                key[value_offset + col] = static_cast<float>(values[src + col]);
            }
        }

        const auto attend = [&](std::ptrdiff_t job, float* scores) {
            const auto& row = rows[job / heads];
            const auto visible = row.position + 1;
            const auto offset = job * head_width;
            const auto kv_offset = (job % heads / group_size) * head_width;
            const auto* query = queries + offset;
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t pos = 0; pos < visible; ++pos) {
                const auto* key = key_at(row, pos) + kv_offset;
                float dot = 0.0f;
                for (std::size_t col = 0; col < head_width; ++col) dot += static_cast<float>(query[col]) * key[col];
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
                const auto* value = key_at(row, pos) + value_offset + kv_offset;
                const float weight = scores[pos] / denominator;
                for (std::size_t col = 0; col < head_width; ++col) out[col] += weight * value[col];
            }
        };
#if defined(_OPENMP) && __has_include(<omp.h>)
        if (threads > 1) {
            // 长短请求混排时动态分配整行；行数较少时拆到单个 Q 头。
            const int chunk = q.size(0) >= 2 * threads ? heads : 1;
#pragma omp parallel for schedule(dynamic, chunk) num_threads(threads)
            for (std::ptrdiff_t job = 0; job < jobs; ++job) {
                attend(job, scratch + omp_get_thread_num() * max_kv_len);
            }
            return;
        }
#endif
        for (std::ptrdiff_t job = 0; job < jobs; ++job) attend(job, scratch);
    });
}

}  // namespace mtensor
