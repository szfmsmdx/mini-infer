#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/position_embedding.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "mini_infer/core/autograd/autograd.h"
#include "ops/common/attention_shape.h"
#include "ops/common/input_checks.h"

namespace mtensor {

namespace {

Tensor ApplyRoPE(const Tensor& x, int head_width, float base,
                 bool inverse, int pos_offset) {
    NogradNode guard;
    Tensor output(x.shape(), x.dtype(), x.device());
    const Tensor packed = Packed(x);
    GetKernelTable().rope.call(
        x.device(), "rope", packed, head_width, base, inverse, pos_offset, true, output);
    return output;
}

class RoPENode : public AutogradNode {
public:
    int head_width = 0;
    float base = 10000.0f;
    int pos_offset = 0;

    std::vector<Tensor> backward(const Tensor& output_grad) override {
        return {ApplyRoPE(output_grad, head_width, base, true, pos_offset)};
    }
};

Tensor ApplyPackedRoPE(const Tensor& x, int head_width, float base, bool inverse, bool interleaved,
                       const std::vector<int>& cu_seqlens, const std::vector<int>& position_offsets) {
    NoGradGuard no_grad;
    const Tensor packed = Packed(x);
    Tensor output(x.shape(), x.dtype(), x.device());
    for (std::size_t i = 0; i < position_offsets.size(); ++i) {
        const int start = cu_seqlens[i];
        const int count = cu_seqlens[i + 1] - start;
        const auto rows = packed.narrow(0, start, count);
        auto rotated = output.narrow(0, start, count);
        GetKernelTable().rope.call(x.device(), "packed_rope", rows, head_width, base, inverse,
                                   position_offsets[i], interleaved, rotated);
    }
    return output;
}

class PackedRoPENode : public AutogradNode {
public:
    int head_width = 0;
    float base = 10000.0f;
    bool interleaved = true;
    std::vector<int> cu_seqlens;
    std::vector<int> position_offsets;

    std::vector<Tensor> backward(const Tensor& output_grad) override {
        return {ApplyPackedRoPE(output_grad, head_width, base, true, interleaved, cu_seqlens, position_offsets)};
    }
};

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
    Tensor output = ApplyRoPE(x, head_width, base, false, pos_offset);
    if (ShouldRecordGrad({&x}, output.dtype())) {
        auto node = std::make_shared<RoPENode>();
        node->record_inputs({x});
        node->head_width = head_width;
        node->base = base;
        node->pos_offset = pos_offset;
        output.set_grad_node(std::move(node));
    }
    return output;
}

Tensor packed_rope(const Tensor& x, int heads, const std::vector<int>& cu_seqlens,
                   const std::vector<int>& position_offsets, float base, bool interleaved) {
    profile::Scope trace(profile::Tag::PackedRope);
    const int head_width = CheckRoPE(x, heads, base);
    if (cu_seqlens.size() != position_offsets.size() + 1 || cu_seqlens.front() != 0 ||
        cu_seqlens.back() != x.size(0)) {
        throw std::invalid_argument("packed_rope: sequence offsets must cover the input rows");
    }
    for (std::size_t i = 0; i < position_offsets.size(); ++i) {
        const int start = cu_seqlens[i];
        const int end = cu_seqlens[i + 1];
        if (end <= start || end > x.size(0) || position_offsets[i] < 0 ||
            position_offsets[i] > std::numeric_limits<int>::max() - (end - start)) {
            throw std::invalid_argument("packed_rope: invalid sequence position range");
        }
    }

    Tensor output = ApplyPackedRoPE(x, head_width, base, false, interleaved, cu_seqlens, position_offsets);
    if (ShouldRecordGrad({&x}, output.dtype())) {
        auto node = std::make_shared<PackedRoPENode>();
        node->record_inputs({x});
        node->head_width = head_width;
        node->base = base;
        node->interleaved = interleaved;
        node->cu_seqlens = cu_seqlens;
        node->position_offsets = position_offsets;
        output.set_grad_node(std::move(node));
    }
    return output;
}

}  // namespace mtensor
