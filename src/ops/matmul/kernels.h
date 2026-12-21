#pragma once

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

class Tensor;

// 混合输入的通用路径只转换左侧激活，保持右侧权重的布局和精度。
Tensor MatmulInput(const Tensor& a, Dtype weight_dtype);

void MatmulCPU(const Tensor& a, const Tensor& b, Tensor& output);
void MatmulCUDA(const Tensor& a, const Tensor& b, Tensor& output);

void MatmulBackwardCPU(const Tensor& a, const Tensor& b, const Tensor& grad,
                       Tensor& da, Tensor& db);
void MatmulBackwardCUDA(const Tensor& a, const Tensor& b, const Tensor& grad,
                        Tensor& da, Tensor& db);

}  // namespace mtensor
