#pragma once

namespace mtensor {

struct LoadConfig {
    // 仅供推理。允许后端在加载时重排支持的投影权重，可能改变浮点累加顺序。
    bool weight_packing = false;
};

} // namespace mtensor
