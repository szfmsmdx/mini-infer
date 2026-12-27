#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 每个 Worker 在初始化时登记缓冲区。同名表示共享存储，调用方负责安排读写顺序。
class BufferManager {
public:
    explicit BufferManager(Device device)
        : device_(device) {}

    // 首次按最大形状分配，重复登记要求形状和精度一致。执行时用 narrow 取有效行。
    Tensor create_buffer(std::string_view name, std::initializer_list<int> shape, Dtype dtype);

    // 按名称统计已登记的 Tensor 字节数，不含分配器对齐和缓存开销。
    std::size_t get_buffer_memory_used() const;

private:
    Device device_;
    std::unordered_map<std::string, Tensor> buffers_;
};

} // namespace mtensor
