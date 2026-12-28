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

namespace {

void CheckTokenIds(const Tensor& ids) {
    if (ids.empty() || ids.dim() != 1 || ids.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("Model input requires a nonempty Int32 token vector");
    }
}

} // namespace

ModelInputItem::ModelInputItem(std::size_t num_input_tokens, std::size_t kv_len, KVBlockTable blocks,
                               bool is_decode, std::optional<std::size_t> req_id, bool need_sample)
    : num_input_tokens_(num_input_tokens), kv_len_(kv_len), is_decode_(is_decode),
      blocks_(std::move(blocks)), req_id_(req_id), need_sample_(need_sample) {
    if (!num_input_tokens_) throw std::invalid_argument("Each sequence requires at least one token");
    if (num_input_tokens_ > std::numeric_limits<int>::max()) {
        throw std::out_of_range("Model input exceeds the supported token range");
    }
}

struct ModelInput::Batch {
    explicit Batch(std::vector<ModelInputItem> batches, std::optional<std::size_t> packed_length = std::nullopt);

    std::vector<ModelInputItem> batches_;
    std::vector<int> cu_seqlens_q_{0};
    int max_kv_len_ = 0;
    bool has_history_ = false;
    Tensor position_ids_;
    KVBlockTable blocks_;
    std::vector<std::size_t> block_starts_;
    std::once_flag validated[2]; // 反向不能复用推理时较宽松的共享页校验。
    std::once_flag positions_uploaded;
    std::optional<Tensor> cuda_positions;
    std::once_flag tables_uploaded;
    std::optional<DataPtr> tables;
};

ModelInput::Batch::Batch(std::vector<ModelInputItem> batches, std::optional<std::size_t> packed_length)
    : batches_(std::move(batches)) {
    if (batches_.empty()) {
        if (packed_length.value_or(0)) throw std::invalid_argument("Empty batches cannot contain token IDs");
        return;
    }
    cu_seqlens_q_.reserve(batches_.size() + 1);
    blocks_.dtype = batches_.front().block_table().dtype;
    blocks_.device = batches_.front().block_table().device;
    for (const auto& item : batches_) {
        if (item.block_table().dtype != blocks_.dtype) {
            throw std::invalid_argument("All requests in a batch must use the same KV cache dtype");
        }
        if (item.block_table().device != blocks_.device) {
            throw std::invalid_argument("All requests in a batch must use the same KV cache device");
        }
        const int tokens = static_cast<int>(item.num_input_tokens());
        const auto start = cu_seqlens_q_.back();
        if (tokens > std::numeric_limits<int>::max() - start ||
            item.kv_len() > static_cast<std::size_t>(std::numeric_limits<int>::max() - tokens)) {
            throw std::out_of_range("Model input exceeds the supported token range");
        }
        cu_seqlens_q_.push_back(start + tokens);
        max_kv_len_ = std::max(max_kv_len_, static_cast<int>(item.kv_len()) + tokens);
        has_history_ = has_history_ || item.kv_len() != 0;
    }

    // 先核对总长度，避免错误的请求长度导致按 token 分配过大的位置和页表。
    const int total = cu_seqlens_q_.back();
    if (packed_length && *packed_length != static_cast<std::size_t>(total)) {
        throw std::invalid_argument("Packed token IDs must match the batch length");
    }
    position_ids_ = Tensor({total}, Dtype::kInt32);
    auto* positions = static_cast<std::int32_t*>(position_ids_.data_ptr());
    block_starts_.reserve(total);
    for (std::size_t i = 0; i < batches_.size(); ++i) {
        const auto& item = batches_[i];
        std::iota(positions + cu_seqlens_q_[i], positions + cu_seqlens_q_[i + 1], item.kv_len());
        block_starts_.insert(block_starts_.end(), item.num_input_tokens(), blocks_.addresses.size());
        const auto& addresses = item.block_addresses();
        blocks_.addresses.insert(blocks_.addresses.end(), addresses.begin(), addresses.end());
    }
}

ModelInput::ModelInput(std::vector<ModelInputItem> batches, Tensor input_ids)
    : input_ids_(std::move(input_ids)) {
    if (!input_ids_.empty()) {
        CheckTokenIds(input_ids_);
        if (!input_ids_.is_contiguous()) throw std::invalid_argument("Packed token IDs must be contiguous");
    }
    batch_ = std::make_shared<Batch>(std::move(batches), input_ids_.numel());
}

ModelInput::ModelInput(std::vector<Sequence> sequences) {
    std::vector<ModelInputItem> batches;
    batches.reserve(sequences.size());
    for (auto& seq : sequences) {
        CheckTokenIds(seq.input_ids);
        batches.emplace_back(seq.input_ids.size(0), seq.kv_len, std::move(seq.blocks),
                             seq.is_decode, seq.req_id, seq.need_sample);
    }
    batch_ = std::make_shared<Batch>(std::move(batches));
    if (sequences.empty()) return;

    // 手动传入的分散 ID 只在构造时拼接一次。KV 页始终留在块池所在设备。
    const auto device = sequences.front().input_ids.device();
    const auto& offsets = cu_seqlens_q();
    input_ids_ = Tensor({offsets.back()}, Dtype::kInt32, device);
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        const auto& ids = sequences[i].input_ids;
        input_ids_.narrow(0, offsets[i], ids.size(0)).copy_(ids.to(device));
    }
}

const std::vector<ModelInputItem>& ModelInput::batches() const noexcept {
    return batch_->batches_;
}
const std::vector<int>& ModelInput::cu_seqlens_q() const noexcept {
    return batch_->cu_seqlens_q_;
}
int ModelInput::max_kv_len() const noexcept {
    return batch_->max_kv_len_;
}
bool ModelInput::has_history() const noexcept {
    return batch_->has_history_;
}
Dtype ModelInput::kv_cache_dtype() const noexcept {
    return batch_->blocks_.dtype;
}
Device ModelInput::kv_cache_device() const noexcept {
    return batch_->blocks_.device;
}
const std::vector<void*>& ModelInput::block_addresses() const noexcept {
    return batch_->blocks_.addresses;
}
const std::vector<std::size_t>& ModelInput::block_starts() const noexcept {
    return batch_->block_starts_;
}

void ModelInput::validate_ids(std::size_t context_length) const {
    if (batches().empty()) throw std::invalid_argument("Model input requires at least one input sequence");
    if (static_cast<std::size_t>(max_kv_len()) > context_length) {
        throw std::invalid_argument("Model input sequence exceeds context_length");
    }
    // 调用方持有的 Tensor 别名可能通过 to_ 改过类型，按 Int32 上传前需再次确认。
    CheckTokenIds(input_ids_);
}

Tensor ModelInput::pack_ids(Device device, std::size_t context_length) const {
    validate_ids(context_length);
    return input_ids_.device() == device ? input_ids_.clone() : input_ids_.to(device);
}

ModelInput ModelInput::upload_ids(Tensor& buffer, std::size_t context_length) const {
    validate_ids(context_length);
    auto ids = buffer.narrow(0, 0, input_ids_.size(0));
    ids.update_version();
    CopyBytes(ids.data_ptr(), ids.device(), input_ids_.data_ptr(), input_ids_.device(), input_ids_.nbytes());

    auto prepared = *this;
    prepared.input_ids_ = std::move(ids);
    return prepared;
}

const Tensor& ModelInput::position_ids(Device device) const {
    if (batch_->batches_.empty()) throw std::invalid_argument("Model input requires at least one input sequence");
    // 位置直接参与 KV 寻址，拒绝经共享句柄原地修改的数据。
    CheckVersion(batch_->position_ids_, 0, "Model input positions were modified");
    if (device == Device::kCPU) return batch_->position_ids_;
    std::call_once(batch_->positions_uploaded, [&] {
        batch_->cuda_positions.emplace(batch_->position_ids_.to(Device::kCUDA));
    });
    CheckVersion(*batch_->cuda_positions, 0, "Model input positions were modified");
    return *batch_->cuda_positions;
}

std::size_t ModelInput::validate_blocks(bool record_grad) const {
    if (profile_block_size_) return profile_block_size_;
    const auto block_size = Block::block_size();
    if (!block_size) throw std::logic_error("Initialize the KV block pool before paged attention");
    std::call_once(batch_->validated[record_grad], [&] {
        std::unordered_map<void*, bool> readable;
        for (const auto& item : batch_->batches_) {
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
    if (device == Device::kCPU) return {batch_->blocks_.addresses.data(), batch_->block_starts_.data()};
    std::call_once(batch_->tables_uploaded, [&] {
        auto count = batch_->blocks_.addresses.size();
        if (profile_block_size_) {
            // 无 KV 试跑也要把整步常驻的页表计入峰值显存。
            for (const auto& item : batch_->batches_) {
                count += (item.kv_len() + item.num_input_tokens() - 1) / profile_block_size_ + 1;
            }
        }
        const auto start_bytes = batch_->block_starts_.size() * sizeof(std::size_t);
        const auto address_bytes = count * sizeof(void*);
        auto tables = GetAllocator(Device::kCUDA).allocate(start_bytes + address_bytes);
        if (!profile_block_size_) {
            auto* data = static_cast<std::byte*>(tables.get());
            CopyBytes(data, Device::kCUDA, batch_->block_starts_.data(), Device::kCPU, start_bytes);
            CopyBytes(data + start_bytes, Device::kCUDA, batch_->blocks_.addresses.data(), Device::kCPU, address_bytes);
        }
        batch_->tables.emplace(std::move(tables));
    });
    const auto* starts = static_cast<const std::size_t*>(batch_->tables->get());
    return {reinterpret_cast<void* const*>(starts + batch_->block_starts_.size()), starts};
}

} // namespace mtensor
