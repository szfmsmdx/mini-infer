#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "mini_infer/core/tensor/dtype.h"
#include "mini_infer/core/tensor/layout_view.h"
#include "mini_infer/core/tensor/storage.h"

namespace mtensor {

class Tensor;
struct AutogradMetadata;

void CheckLayoutRank(std::size_t rank);

struct TensorImpl {
    TensorImpl(std::shared_ptr<Storage> storage, ShapeView shape, StrideView stride,
               std::size_t storage_offset, Dtype dtype, Device device,
               std::shared_ptr<std::uint64_t> version = {});

    // 拷贝的句柄共享同一份 TensorImpl；独立视图只有存储和版本与它共享。
    static bool HasStorageViews(const Tensor& tensor);
    // replacement 必须是新建的临时 Tensor 或视图。保留 target 的句柄身份并使旧快照失效。
    static void ReplaceData(Tensor& target, Tensor&& replacement);

    std::shared_ptr<Storage> storage;
    std::size_t storage_offset;  // 相对 Storage 起点的元素偏移，不是相对父视图
    Dtype dtype;
    Device empty_device;  // 仅在没有 Storage 时使用；其余情况以 Storage 的设备为准
    int rank;
    int shape[kMaxDim]{};
    std::size_t stride[kMaxDim]{};
    std::size_t numel;
    std::shared_ptr<std::uint64_t> version;
    std::shared_ptr<AutogradMetadata> autograd_meta;
};

}  // namespace mtensor
