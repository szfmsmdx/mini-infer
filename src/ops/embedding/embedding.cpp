#include <memory>
#include <utility>
#include <vector>

#include "mini_infer/ops/embedding.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "mini_infer/core/autograd/autograd.h"
#include "ops/common/input_checks.h"
#include "core/tensor/check.h"

namespace mtensor {

namespace {

class EmbeddingNode : public AutogradNode {
public:
    SavedTensor saved_indices;

    std::vector<Tensor> backward(const Tensor& output_grad) override {
        const Tensor indices = saved_indices.unpack("embedding indices");
        const Tensor& weight = inputs[0];
        const Tensor ids = Packed(indices);
        Tensor weight_grad(weight.shape(), weight.dtype(), weight.device());
        weight_grad.zero_();
        const Tensor grad = Packed(output_grad);
        GetKernelTable().embedding_backward.call(
            weight.device(), "embedding backward", grad, ids, weight_grad);
        return {weight_grad};
    }
};

Tensor CheckAndPackEmbeddingIndices(const Tensor& weight, const Tensor& indices) {
    CheckFloatMatrix(weight, "embedding weight must be a nonempty floating-point matrix",
                     {Dtype::kFloat32, Dtype::kFloat16, Dtype::kBFloat16});
    return CheckAndPackIndices(indices, weight, weight.size(0));
}

} // namespace

Tensor embedding(const Tensor& weight, const Tensor& indices) {
    profile::Scope trace(profile::Tag::EmbeddingOp);
    const Tensor ids = CheckAndPackEmbeddingIndices(weight, indices);
    const Tensor packed_weight = Packed(weight);
    Tensor output({ids.size(0), weight.size(1)}, weight.dtype(), weight.device());
    GetKernelTable().embedding.call(weight.device(), "embedding", packed_weight, ids, output);
    if (ShouldRecordGrad({&weight}, output.dtype())) {
        auto node = std::make_shared<EmbeddingNode>();
        node->record_inputs({weight});
        node->saved_indices = SavedTensor(indices);
        output.set_grad_node(std::move(node));
    }
    return output;
}

Tensor& embedding_out(const Tensor& weight, const Tensor& indices, Tensor& out) {
    profile::Scope trace(profile::Tag::EmbeddingOp);
    const Tensor ids = CheckAndPackEmbeddingIndices(weight, indices);
    const int shape[] = {ids.size(0), weight.size(1)};
    CheckInferenceOutput(out, {shape, 2}, weight.dtype(), weight.device(), {&weight, &indices},
                         "embedding_out: expected NoGradGuard and an independent contiguous [tokens, channels] output");
    const Tensor packed_weight = Packed(weight);
    out.update_version();
    GetKernelTable().embedding.call(weight.device(), "embedding", packed_weight, ids, out);
    return out;
}

}  // namespace mtensor
