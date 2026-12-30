#pragma once

#include <array>

namespace mtensor {

class Tensor;

// 只用于已知是 Linear 权重的 Tensor。校验物理布局，返回逻辑形状 [N,K]。
std::array<int, 2> LinearWeightShape(const Tensor& weight);

// 加载器据此跳过不适用的参数；实际能否打包还取决于 CPU 指令集和权重值。
bool can_pack_linear_weight(const Tensor& weight);
// source 指向独立的、长度为 weight.nbytes() 的 checkpoint 字节区。失败不修改 weight。
bool try_pack_linear_weight(const void* source, Tensor& weight);
// 普通权重直接返回原句柄，打包权重按 [N,K] 顺序还原，不改动原存储。
Tensor unpack_linear_weight(const Tensor& weight);

} // namespace mtensor
