#pragma once

namespace mtensor {

class Tensor;

// 同类型走 copy_；跨类型直接写入已有的连续输出，不建图。
Tensor& cast_out(const Tensor& src, Tensor& dst);

}  // namespace mtensor
