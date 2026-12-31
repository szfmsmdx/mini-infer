#pragma once

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

class DeviceContext;
class Tensor;

// 混合输入的通用路径只转换左侧激活，保持右侧权重的布局和精度。
Tensor MatmulInput(const Tensor& a, Dtype weight_dtype);

// CPU 推理投影的物理布局为 [N/16, K/group, 16, group]。
inline constexpr int kPackedColumns = 16;
bool TryPackLinearWeightCPU(DeviceContext&, const void* source, Tensor& weight);
void PackedMatmulCPU(const Tensor& x, const Tensor& packed, Tensor& output);

void MatmulCPU(const Tensor& a, const Tensor& b, Tensor& output);
void MatmulCUDA(const Tensor& a, const Tensor& b, Tensor& output);

void MatmulBackwardCPU(const Tensor& a, const Tensor& b, const Tensor& grad,
                       Tensor& da, Tensor& db);
void MatmulBackwardCUDA(const Tensor& a, const Tensor& b, const Tensor& grad,
                        Tensor& da, Tensor& db);

}  // namespace mtensor
