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
    int head_width = 0;
    float base = 10000.0f;
    int pos_offset = 0;
    bool interleaved = true;
    SavedTensor position_ids;

    std::vector<Tensor> backward(const Tensor& output_grad) override;
};

Tensor ApplyRoPE(const Tensor& x, int head_width, float base, bool inverse, int pos_offset,
                 bool interleaved, const Tensor& position_ids = {}) {
    Tensor output(x.shape(), x.dtype(), x.device());
    GetKernelTable().rope.call(x.device(), "rope", Packed(x), head_width, base, inverse,
                               pos_offset, Packed(position_ids), interleaved, output);
    if (!inverse && ShouldRecordGrad({&x}, output.dtype())) {
        auto node = std::make_shared<RoPENode>();
        node->record_inputs({x});
        node->head_width = head_width;
        node->base = base;
        node->pos_offset = pos_offset;
        node->interleaved = interleaved;
        node->position_ids = SavedTensor(position_ids);
        output.set_grad_node(std::move(node));
    }
    return output;
}

std::vector<Tensor> RoPENode::backward(const Tensor& output_grad) {
    return {ApplyRoPE(output_grad, head_width, base, true, pos_offset, interleaved,
                      position_ids.unpack("RoPE position_ids"))};
}

int CheckRoPE(const Tensor& x, int heads, float base) {
    CheckFloatMatrix(x, "rope input must be a nonempty FP32 or BF16 matrix", {Dtype::kFloat32, Dtype::kBFloat16});
    const int head_width = HeadWidth(x.size(1), heads);
    if (head_width % 2 != 0 || !std::isfinite(base) || base <= 0.0f) {
        throw std::invalid_argument("rope requires an even head width and a finite positive base");
    }
    return head_width;
}

} // namespace

Tensor rope(const Tensor& x, int heads, float base, int pos_offset) {
    profile::Scope trace(profile::Tag::Rope);
    const int head_width = CheckRoPE(x, heads, base);
    if (pos_offset < 0) {
        throw std::invalid_argument("rope: pos_offset must be nonnegative");
    }
    return ApplyRoPE(x, head_width, base, false, pos_offset, true);
}

Tensor packed_rope(const Tensor& x, int heads, const Tensor& position_ids, float base, bool interleaved) {
    profile::Scope trace(profile::Tag::PackedRope);
    const int head_width = CheckRoPE(x, heads, base);
    if (position_ids.dim() != 1 || position_ids.size(0) != x.size(0) || position_ids.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("packed_rope: expected one Int32 position per input row");
    }
    CheckSameDevice(x, position_ids, "packed_rope: positions and input must be on the same device");
    return ApplyRoPE(x, head_width, base, false, 0, interleaved, position_ids);
}

}  // namespace mtensor
