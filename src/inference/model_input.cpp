#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "mini_infer/inference/model_input.h"
#include "core/runtime/memory.h"
#include "core/tensor/check.h"
#include "inference/block_manager.h"

namespace mtensor {

struct ModelInput::BlockCache {
    std::once_flag validated[2]; // 反向不能复用推理时较宽松的共享页校验。
    std::once_flag positions_uploaded;
    std::optional<Tensor> cuda_positions;
    std::once_flag tables_uploaded;
    std::optional<DataPtr> tables;
};

ModelInputItem::ModelInputItem(Tensor input_ids, std::size_t kv_len, KVBlockTable blocks,
                               bool is_decode, std::optional<std::size_t> req_id, bool need_sample)
    : input_ids_(std::move(input_ids)), kv_len_(kv_len), is_decode_(is_decode),
      blocks_(std::move(blocks)), req_id_(req_id), need_sample_(need_sample) {
    if (input_ids_.empty() || input_ids_.dim() != 1 || input_ids_.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("ModelInputItem requires a nonempty Int32 token vector");
    }
}

ModelInput::ModelInput(std::vector<ModelInputItem> batches)
    : block_cache_(std::make_shared<BlockCache>()), batches_(std::move(batches)), cu_seqlens_q_{0} {
    if (batches_.empty()) return;
    blocks_.dtype = batches_.front().block_table().dtype;
    for (const auto& item : batches_) {
        if (item.block_table().dtype != blocks_.dtype) {
            throw std::invalid_argument("All requests in a batch must use the same KV cache dtype");
        }
        const int tokens = item.input_ids().size(0);
        const auto start = cu_seqlens_q_.back();
        if (tokens > std::numeric_limits<int>::max() - start ||
            item.kv_len() > static_cast<std::size_t>(std::numeric_limits<int>::max() - tokens)) {
            throw std::out_of_range("Model input exceeds the supported token range");
        }
        cu_seqlens_q_.push_back(start + tokens);
        max_kv_len_ = std::max(max_kv_len_, static_cast<int>(item.kv_len()) + tokens);
        has_history_ = has_history_ || item.kv_len() != 0;

        block_starts_.insert(block_starts_.end(), tokens, blocks_.addresses.size());
        const auto& addresses = item.block_addresses();
        blocks_.addresses.insert(blocks_.addresses.end(), addresses.begin(), addresses.end());
    }
    position_ids_ = Tensor({cu_seqlens_q_.back()}, Dtype::kInt32);
    auto* positions = static_cast<std::int32_t*>(position_ids_.data_ptr());
    for (std::size_t i = 0; i < batches_.size(); ++i) {
        std::iota(positions + cu_seqlens_q_[i], positions + cu_seqlens_q_[i + 1], batches_[i].kv_len());
    }
}

const Tensor& ModelInput::position_ids(Device device) const {
    if (batches_.empty()) throw std::invalid_argument("Model input requires at least one input sequence");
    // 位置直接参与 KV 寻址，拒绝经共享句柄原地修改的数据。
    CheckVersion(position_ids_, 0, "Model input positions were modified");
    if (device == Device::kCPU) return position_ids_;
    std::call_once(block_cache_->positions_uploaded, [&] {
        block_cache_->cuda_positions.emplace(position_ids_.to(Device::kCUDA));
    });
    CheckVersion(*block_cache_->cuda_positions, 0, "Model input positions were modified");
    return *block_cache_->cuda_positions;
}

std::size_t ModelInput::validate_blocks(bool record_grad) const {
    if (profile_block_size_) return profile_block_size_;
    const auto block_size = Block::block_size();
    if (!block_size) throw std::logic_error("Initialize the KV block pool before paged attention");
    std::call_once(block_cache_->validated[record_grad], [&] {
        std::unordered_map<void*, bool> readable;
        for (const auto& item : batches_) {
            const auto& block_addresses = item.block_addresses();
            const auto total_len = item.kv_len() + item.num_input_tokens();
            const auto needed_blocks = (total_len - 1) / block_size + 1;
            if (block_addresses.size() < needed_blocks) {
                throw std::out_of_range("KV block table does not cover the input tokens");
            }

            // CPU 和 CUDA 都先写全批 KV 再读。推理时前序 prefill 写满的块
            // 可供后续请求只读；半块不能共享，也不能先读后写或有多个写入者。
            const auto first_writable_block = item.kv_len() / block_size;
            for (std::size_t block = 0; block < needed_blocks; ++block) {
                auto* block_address = block_addresses[block];
                // D64 内核以 32 位为单位读一对半精度元素。
                if (!block_address || reinterpret_cast<std::uintptr_t>(block_address) % alignof(float) != 0) {
                    throw std::invalid_argument("KV block addresses must be non-null and 4-byte aligned");
                }
                const bool writable = block >= first_writable_block;
                const bool shareable = !writable || (!record_grad && item.is_prefill() && block < total_len / block_size);
                const auto [previous, inserted] = readable.emplace(block_address, shareable);
                if (!inserted && (writable || !previous->second)) {
                    throw std::invalid_argument("Invalid read/write order for a shared KV block");
                }
            }
        }
    });
    return block_size;
}

std::pair<void* const*, const std::size_t*> ModelInput::block_tables(Device device) const {
    if (device == Device::kCPU) return {blocks_.addresses.data(), block_starts_.data()};
    std::call_once(block_cache_->tables_uploaded, [&] {
        auto count = blocks_.addresses.size();
        if (profile_block_size_) {
            // 无 KV 试跑也要把整步常驻的页表计入峰值显存。
            for (const auto& item : batches_) {
                count += (item.kv_len() + item.num_input_tokens() - 1) / profile_block_size_ + 1;
            }
        }
        const auto start_bytes = block_starts_.size() * sizeof(std::size_t);
        const auto address_bytes = count * sizeof(void*);
        auto tables = GetAllocator(Device::kCUDA).allocate(start_bytes + address_bytes);
        if (!profile_block_size_) {
            auto* data = static_cast<std::byte*>(tables.get());
            CopyBytes(data, Device::kCUDA, block_starts_.data(), Device::kCPU, start_bytes);
            CopyBytes(data + start_bytes, Device::kCUDA, blocks_.addresses.data(), Device::kCPU, address_bytes);
        }
        block_cache_->tables.emplace(std::move(tables));
    });
    const auto* starts = static_cast<const std::size_t*>(block_cache_->tables->get());
    return {reinterpret_cast<void* const*>(starts + block_starts_.size()), starts};
}

Tensor ModelInput::pack_ids(Device device, std::size_t context_length) const {
    if (batches_.empty()) throw std::invalid_argument("Model input requires at least one input sequence");
    Tensor ids({cu_seqlens_q_.back()}, Dtype::kInt32, device);
    for (std::size_t i = 0; i < batches_.size(); ++i) {
        const auto& batch = batches_[i];
        if (batch.kv_len() + batch.num_input_tokens() > context_length) {
            throw std::invalid_argument("Model input sequence exceeds context_length");
        }
        ids.narrow(0, cu_seqlens_q_[i], cu_seqlens_q_[i + 1] - cu_seqlens_q_[i]).copy_(batch.input_ids());
    }
    return ids;
}

} // namespace mtensor
