#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 两个输入须同类型，输出沿用输入精度。浮点矩乘支持自动微分。
Tensor matmul(const Tensor& a, const Tensor& b);

// 输出须是独立的连续 Tensor，shape 为 [a.size(0), b.size(1)]。
// 浮点输入精度不同时，先将左侧激活转换到右侧权重的精度；FP32 累加，
// 直接写入 out 指定的 FP16、BF16 或 FP32。整数要求三个 Tensor 同类型。
// 写入前递增输出版本；不创建反向节点，也不替换或清除已有节点。
// 调用方须保证这次覆盖不会影响后续反向计算。
Tensor& matmul_out(const Tensor& a, const Tensor& b, Tensor& out);

}  // namespace mtensor
