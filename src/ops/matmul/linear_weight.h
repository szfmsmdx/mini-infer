#pragma once

#include <array>

#include "mini_infer/core/tensor/device.h"
#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

class Tensor;

// 只用于已知是 Linear 权重的 Tensor。校验物理布局，返回逻辑形状 [N,K]。
std::array<int, 2> LinearWeightShape(const Tensor& weight);

// 只检查布局。实际能否打包还取决于 CPU 指令集和权重值。
bool IsPackableLinearLayout(const Tensor& weight);
// source 指向独立的、长度为 weight.nbytes() 的 checkpoint 字节区。失败不修改 weight。
bool TryPackLinearWeight(const void* source, Tensor& weight);
// 重新加载时用新的 [N,K] 数据替换打包权重，无需还原旧值。
void ReloadPlainLinearWeight(const void* source, Tensor& weight);
// 普通权重直接返回原句柄，打包权重按 [N,K] 顺序还原，不改动原存储。
Tensor UnpackLinearWeight(const Tensor& weight);
void ConvertLinearWeight(Tensor& weight, Device device, Dtype dtype);

} // namespace mtensor
