#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/position_embedding.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "core/tensor/check.h"
#include "mini_infer/core/autograd/autograd.h"
#include "ops/common/attention_shape.h"
#include "ops/common/input_checks.h"

namespace mtensor {

namespace {

class RoPENode : public AutogradNode {
public:
    RoPEParams params;
    SavedTensor position_ids;

    std::vector<Tensor> backward(const Tensor& output_grad) override;
};

void RecordRoPE(const Tensor& x, const RoPEParams& params, const Tensor& position_ids, Tensor& output) {
    if (!ShouldRecordGrad({&x}, output.dtype())) return;
    auto node = std::make_shared<RoPENode>();
    node->record_inputs({x});
    node->params = params;
    node->position_ids = SavedTensor(position_ids);
    output.set_grad_node(std::move(node));
}

Tensor ApplyRoPE(const Tensor& x, const RoPEParams& params, const Tensor& position_ids = {}) {
    Tensor output(x.shape(), x.dtype(), x.device());
    GetKernelTable().rope.call(x.device(), "rope", Packed(x), nullptr, Packed(position_ids), params, output, nullptr);
    if (!params.inverse) RecordRoPE(x, params, position_ids, output);
    return output;
}

std::vector<Tensor> RoPENode::backward(const Tensor& output_grad) {
    auto backward_params = params;
    backward_params.inverse = true;
    return {ApplyRoPE(output_grad, backward_params, position_ids.unpack("RoPE position_ids"))};
}

int CheckRoPE(const Tensor& x, int heads, float base) {
    CheckFloatMatrix(x, "rope input must be a nonempty FP32 or BF16 matrix", {Dtype::kFloat32, Dtype::kBFloat16});
    const int head_width = HeadWidth(x.size(1), heads);
    if (head_width % 2 != 0 || !std::isfinite(base) || base <= 0.0f) {
        throw std::invalid_argument("rope requires an even head width and a finite positive base");
    }
    return head_width;
}

void CheckPositions(const Tensor& x, const Tensor& position_ids) {
    if (position_ids.dim() != 1 || position_ids.size(0) != x.size(0) || position_ids.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("packed_rope: expected one Int32 position per input row");
    }
    CheckSameDevice(x, position_ids, "packed_rope: positions and input must be on the same device");
}

RoPEParams CheckPackedRoPE(const Tensor& q, const Tensor& k, int heads, const Tensor& position_ids,
                           float base, bool interleaved) {
    const int head_width = CheckRoPE(q, heads, base);
    CheckPositions(q, position_ids);
    CheckSameDevice(q, k, "packed_rope: Q and K must be on the same device");
    CheckSameDtype(q, k, "packed_rope: Q and K must have the same dtype");
    if (k.dim() != 2 || k.size(0) != q.size(0) || k.size(1) % head_width != 0) {
        throw std::invalid_argument("packed_rope: K must have the same token count and head width as Q");
    }
    return {head_width, base, interleaved};
}

} // namespace

Tensor rope(const Tensor& x, int heads, float base, int pos_offset) {
    profile::Scope trace(profile::Tag::Rope);
    const int head_width = CheckRoPE(x, heads, base);
    if (pos_offset < 0) {
        throw std::invalid_argument("rope: pos_offset must be nonnegative");
    }
    return ApplyRoPE(x, {head_width, base, true, pos_offset});
}

Tensor packed_rope(const Tensor& x, int heads, const Tensor& position_ids, float base, bool interleaved) {
    profile::Scope trace(profile::Tag::PackedRope);
    const int head_width = CheckRoPE(x, heads, base);
    CheckPositions(x, position_ids);
    return ApplyRoPE(x, {head_width, base, interleaved}, position_ids);
}

std::pair<Tensor, Tensor> packed_rope(const Tensor& q, const Tensor& k, int heads, const Tensor& position_ids,
                                      float base, bool interleaved) {
    profile::Scope trace(profile::Tag::PackedRope);
    const auto params = CheckPackedRoPE(q, k, heads, position_ids, base, interleaved);
    const auto query = Packed(q);
    const auto key = Packed(k);
    Tensor q_out(q.shape(), q.dtype(), q.device());
    Tensor k_out(k.shape(), k.dtype(), k.device());
    GetKernelTable().rope.call(q.device(), "packed_rope", query, &key, Packed(position_ids), params, q_out, &k_out);

    // 只合并前向计算，两个输出仍可各自独立反向。
    RecordRoPE(q, params, position_ids, q_out);
    RecordRoPE(k, params, position_ids, k_out);
    return {std::move(q_out), std::move(k_out)};
}

void packed_rope_(Tensor& q, Tensor& k, int heads, const Tensor& position_ids, float base, bool interleaved) {
    profile::Scope trace(profile::Tag::PackedRope);
    const auto params = CheckPackedRoPE(q, k, heads, position_ids, base, interleaved);
    CheckInferenceStorage(q, {&k, &position_ids}, "packed_rope_: invalid Q buffer");
    CheckInferenceStorage(k, {&position_ids}, "packed_rope_: invalid K buffer");
    // 每对通道均由同一线程先读完两个值，再写回原位置。
    q.update_version();
    k.update_version();
    GetKernelTable().rope.call(q.device(), "packed_rope_", q, &k, Packed(position_ids), params, q, &k);
}

}  // namespace mtensor
