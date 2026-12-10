#include "backend/dispatch.h"
#include "mini_infer/core/tensor/tensor.h"
#include "ops/activation/kernels.h"
#include "ops/elementwise/kernels.h"
#include "ops/copy/kernels.h"
#include "ops/fill/kernels.h"
#include "ops/matmul/kernels.h"
#include "ops/reduction/kernels.h"
#include "ops/norm/kernels.h"
#include "backend/cuda/cuda_layout.h"

namespace mtensor {
void GreedySampleCUDA(DeviceContext& context, const Tensor& logits, const Tensor& rows, Tensor& token_ids);
void EmbeddingCUDA(const Tensor& weight, const Tensor& indices, Tensor& output);
void EmbeddingGradCUDA(const Tensor& grad, const Tensor& indices, Tensor& weight_grad);
void RoPECUDA(const Tensor& x, int head_width, float base, bool inverse,
              int pos_offset, bool interleaved, Tensor& output);
void CrossEntropyCUDA(const Tensor& logits, const Tensor& targets, Tensor& row_losses);
void CrossEntropyBackwardCUDA(const Tensor& logits, const Tensor& targets,
                              const Tensor& grad, Tensor& logits_grad);
void CausalAttentionCUDA(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                         const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                         Tensor& prob, Tensor& output);
void CausalAttentionGradCUDA(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                             const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                             const Tensor& prob, const Tensor& output_grad,
                             Tensor& dq, Tensor& dk, Tensor& dv);
void PagedCausalAttentionCUDA(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                              Tensor& output);
}

namespace mtensor {

void RegisterCUDAKernels(KernelTable& table) {
    table.greedy_sample.register_fn(Device::kCUDA, GreedySampleCUDA);
    table.add.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, Tensor& out) {
            AddCUDA(a.data_ptr(), b.data_ptr(), out.data_ptr(), out.numel(), a.dtype(),
                    PackLayout(a), PackLayout(b));
        });
    table.sub.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, Tensor& out) {
            SubCUDA(a.data_ptr(), b.data_ptr(), out.data_ptr(), out.numel(), a.dtype(),
                    PackLayout(a), PackLayout(b));
        });
    table.mul.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, Tensor& out) {
            MulCUDA(a.data_ptr(), b.data_ptr(), out.data_ptr(), out.numel(), a.dtype(),
                    PackLayout(a), PackLayout(b));
        });
    table.div.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, Tensor& out) {
            DivCUDA(a.data_ptr(), b.data_ptr(), out.data_ptr(), out.numel(), a.dtype(),
                    PackLayout(a), PackLayout(b));
        });
    table.neg.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) {
            NegCUDA(x.data_ptr(), out.data_ptr(), x.numel(), x.dtype(), PackLayout(x));
        });
    table.sqrt.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) {
            SqrtCUDA(x.data_ptr(), out.data_ptr(), x.dtype(), x.numel(), PackLayout(x));
        });
    table.rsqrt.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) { RsqrtCUDA(x, out); });
    table.exp.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) { ExpCUDA(x, out); });
    table.log.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) { LogCUDA(x, out); });
    table.sub_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& grad, Tensor& db) {
            SubBackwardCUDA(grad, db);
        });
    table.mul_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, const Tensor& grad,
            Tensor& da, Tensor& db) {
            MulBackwardCUDA(a, b, grad, da, db);
        });
    table.div_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, const Tensor& grad,
            Tensor& da, Tensor& db) {
            DivBackwardCUDA(a, b, grad, da, db);
        });
    table.neg_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& grad, Tensor& dx) {
            NegBackwardCUDA(grad, dx);
        });
    table.sqrt_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, Tensor& dx) {
            SqrtBackwardCUDA(x, grad, dx);
        });
    table.rsqrt_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, Tensor& dx) {
            RsqrtBackwardCUDA(x, grad, dx);
        });
    table.exp_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& y, const Tensor& grad, Tensor& dx) {
            ExpBackwardCUDA(y, grad, dx);
        });
    table.log_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, Tensor& dx) {
            LogBackwardCUDA(x, grad, dx);
        });
    table.sigmoid.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) { SigmoidCUDA(x, out); });
    table.silu.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) { SiluCUDA(x, out); });
    table.sigmoid_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, Tensor& dx) {
            SigmoidBackwardCUDA(x, grad, dx);
        });
    table.silu_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, Tensor& dx) {
            SiluBackwardCUDA(x, grad, dx);
        });
    table.softmax.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, int dim, Tensor& prob) { SoftmaxCUDA(x, dim, prob); });
    table.softmax_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& prob, const Tensor& grad, int dim, Tensor& dx) {
            SoftmaxBackwardCUDA(prob, grad, dim, dx);
        });
    table.matmul.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, Tensor& out) {
            MatmulCUDA(a.data_ptr(), b.data_ptr(), out.data_ptr(), a.dtype(),
                       a.size(0), a.size(1), b.size(1), a.stride(), b.stride());
        });
    table.matmul_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& a, const Tensor& b, const Tensor& grad,
            Tensor& da, Tensor& db) {
            MatmulBackwardCUDA(a, b, grad, da, db);
        });
    table.embedding.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& weight, const Tensor& indices, Tensor& out) {
            EmbeddingCUDA(weight, indices, out);
        });
    table.embedding_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& grad, const Tensor& indices, Tensor& dw) {
            EmbeddingGradCUDA(grad, indices, dw);
        });
    table.rope.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, int head_width, float base,
            bool inverse, int pos_offset, bool interleaved, Tensor& out) {
            RoPECUDA(x, head_width, base, inverse, pos_offset, interleaved, out);
        });
    table.cross_entropy.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& logits, const Tensor& targets, Tensor& rows) {
            CrossEntropyCUDA(logits, targets, rows);
        });
    table.cross_entropy_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& logits, const Tensor& targets,
            const Tensor& grad, Tensor& dx) {
            CrossEntropyBackwardCUDA(logits, targets, grad, dx);
        });
    table.causal_attention.register_fn(Device::kCUDA, +[](DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads, const Tensor& k_cache, const Tensor& v_cache, int cached_token_len, Tensor& prob, Tensor& out) { CausalAttentionCUDA(q, k, v, heads, k_cache, v_cache, cached_token_len, prob, out); });
    table.causal_attention_backward.register_fn(Device::kCUDA, +[](DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads, const Tensor& k_cache, const Tensor& v_cache, int cached_token_len, const Tensor& prob, const Tensor& output_grad, Tensor& dq, Tensor& dk, Tensor& dv) { CausalAttentionGradCUDA(q, k, v, heads, k_cache, v_cache, cached_token_len,
                                                                                                                                                                                                                                                                                                                                  prob, output_grad, dq, dk, dv); });
    table.paged_causal_attention.register_fn(Device::kCUDA, PagedCausalAttentionCUDA);
    table.rms_norm.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& weight, float eps, Tensor& out) {
            RMSNormCUDA(x, weight, eps, out);
        });
    table.rms_norm_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& weight,
            const Tensor& grad, float eps, Tensor& dx, Tensor& dw) {
            RMSNormBackwardCUDA(x, weight, grad, eps, dx, dw);
        });
    table.copy_strided.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& src, Tensor& dst) {
            CopyCUDA(dst.data_ptr(), src.data_ptr(), PackLayout(dst), PackLayout(src),
                     dst.numel(), dst.element_size());
        });
    table.cast.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& src, Tensor& dst) { CastCUDA(src, dst); });
    table.fill_value.register_fn(Device::kCUDA,
        +[](DeviceContext&, Tensor& dst, const void* value) {
            FillCUDA(dst.data_ptr(), dst.numel(), dst.dtype(), value, PackLayout(dst));
        });
    table.fill_tensor.register_fn(Device::kCUDA,
        +[](DeviceContext&, Tensor& dst, const Tensor& value) {
            FillCUDAFromDevice(dst.data_ptr(), dst.numel(), dst.element_size(),
                               value.data_ptr(), PackLayout(dst));
        });
    table.zero.register_fn(Device::kCUDA,
        +[](DeviceContext&, Tensor& dst) {
            ZeroCUDA(dst.data_ptr(), PackLayout(dst), dst.numel(), dst.element_size());
        });
    table.sum_all.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out) {
            SumCUDA(x.data_ptr(), out.data_ptr(), x.dtype(), PackLayout(x), x.numel());
        });
    table.sum_dim.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, int dim, Tensor& out) {
            SumCUDA(x.data_ptr(), out.data_ptr(), x.dtype(), PackLayout(x), out.numel(), dim);
        });
    table.mean.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, int dim, bool keepdim, Tensor& out) {
            MeanCUDA(x, dim, keepdim, out);
        });
    table.mean_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& grad, int dim, Tensor& dx) {
            MeanBackwardCUDA(x, grad, dim, dx);
        });
    table.extrema.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, Tensor& out,
            std::size_t inner_size, bool maximum) {
            ExtremaCUDA(x, out, inner_size, maximum);
        });
    table.extrema_backward.register_fn(Device::kCUDA,
        +[](DeviceContext&, const Tensor& x, const Tensor& extrema,
            const Tensor& grad, Tensor& dx, std::size_t inner_size) {
            ExtremaGradCUDA(x, extrema, grad, dx, inner_size);
        });
}

}  // namespace mtensor
