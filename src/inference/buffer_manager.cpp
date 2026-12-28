#include <stdexcept>

#include "inference/buffer_manager.h"

namespace mtensor {

Tensor BufferManager::create_buffer(std::string_view name, std::initializer_list<int> shape, Dtype dtype) {
    const auto [it, created] = buffers_.try_emplace(std::string(name), shape, dtype, device_);
    const auto& buffer = it->second;
    if (!created && (buffer.shape() != ShapeView(shape.begin(), shape.size()) || buffer.dtype() != dtype)) {
        throw std::invalid_argument("BufferManager: shape or dtype mismatch for buffer " + it->first);
    }
    // 共享存储和版本号，调用方的 to_() 不会替换管理器持有的 TensorImpl。
    return buffer.detach();
}

std::size_t BufferManager::get_buffer_memory_used() const {
    std::size_t bytes = 0;
    for (const auto& entry : buffers_) bytes += entry.second.nbytes();
    return bytes;
}

} // namespace mtensor
