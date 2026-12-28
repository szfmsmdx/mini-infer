#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "inference/block_manager.h"
#include "core/profiler/metrics.h"
#include "inference/cache_manager.h"
#include "inference/request.h"
#include "inference/scheduler.h"
#include "inference/worker.h"

namespace {

using namespace mtensor;

constexpr std::size_t kBlockSize = 4;
constexpr int kNumLayers = 2;
constexpr int kKvWidth = 3;
constexpr auto kBlockBytes = 2 * kBlockSize * kNumLayers * kKvWidth * sizeof(float);

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void CheckInputIds(const ModelInput& input, const std::vector<int>& offsets, const std::vector<std::int32_t>& expected) {
    Check(input.batches().size() + 1 == offsets.size() && input.cu_seqlens_q() == offsets,
          "input offsets must match the scheduled request boundaries");
    const auto& ids = input.input_ids();
    Check(ids.device() == Device::kCPU && ids.dtype() == Dtype::kInt32 && ids.dim() == 1 && ids.is_contiguous(),
          "scheduler input IDs must be a contiguous Int32 vector on CPU");
    Check(ids.numel() == expected.size() &&
              std::equal(expected.begin(), expected.end(), static_cast<const std::int32_t*>(ids.data_ptr())),
          "input IDs must contain the scheduled tokens in batch order");
}

BlockManagerConfig MakeBlockManagerConfig(std::size_t num_blocks) {
    BlockManagerConfig config;
    config.block_size = kBlockSize;
    config.budget_bytes = num_blocks * kBlockBytes;
    config.num_layers = kNumLayers;
    config.kv_width = kKvWidth;
    return config;
}

void CheckBlockBudget() {
    // 固定 F 和 P，不依赖运行测试时机器还剩多少内存。
    const auto budget = [](std::size_t free) { return ComputeKVCacheBudget(free, 1024, 0.5); };
    Check(budget(1024 + 6 * kBlockBytes + 2) == 3 * kBlockBytes + 1, "ratio applies after subtracting peak");
    Check(budget(1023) == 0 && budget(1024) == 0, "no remaining memory must not underflow");
    Check(budget(1031) == 3, "fractional budget rounds down to whole bytes");
    Check(ComputeKVCacheBudget(1031, 1024, 1.0) == 7, "ratio one keeps all remaining bytes");
    const auto make_pool = [&](std::size_t free) {
        auto config = MakeBlockManagerConfig(0);
        config.budget_bytes = budget(free);
        return BlockManager(config);
    };
    Check(make_pool(1024 + 6 * kBlockBytes + 2).num_blocks() == 3, "discard a partial KV block");
    Check(make_pool(1024 + 2 * kBlockBytes).num_blocks() == 1, "profile leaves exactly one KV block");
    try {
        make_pool(1024 + 2 * (kBlockBytes - 1));
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("a budget one byte short of a block must be rejected");
}

void CheckBlockAllocation() {
    BlockManager blocks(MakeBlockManagerConfig(2));
    Check(blocks.num_blocks() == 2 && blocks.num_free_blocks() == 2, "pool capacity in blocks");

    const auto first = blocks.allocate_block(1);
    Check(first && first->size() == 1 && blocks.num_free_blocks() == 1, "allocate the first block");
    Check(!blocks.allocate_block(2) && blocks.num_free_blocks() == 1, "failed allocation must not consume any blocks");

    const auto second = blocks.allocate_block(1);
    Check(second && second->size() == 1 && second->front() != first->front(), "allocated blocks must be distinct");
    blocks.release_block(first->front());
    const auto reused = blocks.allocate_block(1);
    Check(reused == first && blocks.num_free_blocks() == 0, "released block can be allocated again");
    blocks.release_block(reused->front());
    blocks.release_block(second->front());
}

void CheckBlockPinAndEviction() {
    BlockManager blocks(MakeBlockManagerConfig(1));
    const auto allocated = blocks.allocate_block(1);
    Check(allocated && allocated->size() == 1, "allocate the block to publish");
    const auto id = allocated->front();
    const BlockHash hash = 123;
    blocks.publish_block(id, hash);
    blocks.release_block(id);

    Check(blocks.match_block(hash) == id && blocks.num_free_blocks() == 1,
          "an idle cached block can be found without taking a reference");

    blocks.pin_block({id});
    blocks.pin_block({id});
    Check(blocks.num_free_blocks() == 0 && !blocks.allocate_block(1), "pinned cache must not be overwritten");
    blocks.release_block(id);
    Check(blocks.num_free_blocks() == 0, "one remaining reference must keep the block pinned");
    blocks.release_block(id);
    Check(blocks.num_free_blocks() == 1, "last reference returns the block to the pool");

    const auto reused = blocks.allocate_block(1);
    Check(reused == allocated, "reallocate the cached block");
    Check(!blocks.match_block(hash), "reallocation removes the old prefix index");
    blocks.release_block(reused->front());
}

void CheckDuplicateBlockEviction() {
    BlockManager blocks(MakeBlockManagerConfig(2));
    const auto ids = blocks.allocate_block(2).value();
    // 两个独立的尾块可能在 decode 后写满为同一前缀。
    const BlockHash hash = 123;
    blocks.publish_block(ids[0], hash);
    blocks.publish_block(ids[1], hash);
    const auto first = blocks.match_block(hash).value();
    const auto other = first == ids[0] ? ids[1] : ids[0];
    blocks.release_block(first);
    Check(blocks.match_block(hash) == other, "prefer the pinned copy over a free block");
    Check(blocks.allocate_block(1).value().front() == first && blocks.match_block(hash) == other,
          "reusing the first block must keep the other copy reachable");
    blocks.release_block(other);
    Check(blocks.allocate_block(1).value().front() == other && !blocks.match_block(hash),
          "reusing the last copy must remove the prefix");
}

void CheckRequestAllocation() {
    CacheManager cache(MakeBlockManagerConfig(2));
    const auto& blocks = cache.block_manager();
    Request a({11, 12, 13, 14, 15});
    Request b({21});

    Check(cache.allocate(a, 3) && a.num_blocks() == 1, "three tokens use one block");
    Check(cache.allocate(a, 3) && blocks.num_free_blocks() == 1, "repeating an allocation does not take another block");
    Check(a.num_computed_tokens() == 0, "allocation does not advance compute progress");
    cache.commit(a, 0, 3);
    Check(cache.allocate(b, 1) && blocks.num_free_blocks() == 0, "second request fills the pool");

    Check(cache.allocate(a, 1) && a.num_blocks() == 1, "a full pool still allows writing to the tail block");
    cache.commit(a, 3, 1);
    Check(!cache.allocate(a, 1) && a.num_blocks() == 1 && a.num_computed_tokens() == 4 &&
              blocks.num_free_blocks() == 0,
          "failed growth must preserve request and pool state");

    cache.release(b);
    Check(b.num_blocks() == 0 && blocks.num_free_blocks() == 1, "release clears the request's block table");
    Check(cache.allocate(a, 1) && a.num_blocks() == 2 && a.num_computed_tokens() == 4 &&
              blocks.num_free_blocks() == 0,
          "the fifth token needs the block returned by the second request");
    cache.release(a);
    Check(a.num_blocks() == 0 && blocks.num_free_blocks() == 2, "release returns both blocks");
}

void CheckRequestPrefixReuse() {
    CacheManager cache(MakeBlockManagerConfig(3));
    const auto& blocks = cache.block_manager();
    Request a({11, 12, 13, 14, 21, 22, 23, 24, 31});
    Request b({11, 12, 13, 14, 21, 22, 23, 24, 99});

    // 只模拟前向结束后的进度，不依赖 GPT 或 Attention。
    Check(cache.allocate(a, 7) && a.num_blocks() == 2, "allocate two blocks for the first chunk");
    cache.commit(a, 0, 7);
    const auto first_hit = cache.match_prefix(b, {});
    Check(first_hit.size() == 1, "a partially computed tail block must not be published");

    Check(cache.allocate(a, 2), "allocate the next chunk");
    cache.commit(a, 7, 2);
    cache.release(a);
    const auto prefix_hits = cache.match_prefix(b, {});
    Check(prefix_hits.size() == 2 && prefix_hits.front() == first_hit.front() && blocks.num_free_blocks() == 3 &&
              b.num_blocks() == 0 && b.num_computed_tokens() == 0,
          "query finds the released prefix in order without taking ownership");

    Request exact_prefix({11, 12, 13, 14, 21, 22, 23, 24});
    Check(cache.match_prefix(exact_prefix, {}) == first_hit, "prefix lookup leaves the final prompt token to compute");

    BatchPrefixes batch;
    Check(cache.try_prepare_prefill(b, prefix_hits, 1, batch) && b.num_blocks() == 3 && blocks.num_free_blocks() == 0,
          "prefill pins the two cached blocks and allocates one new block");
    cache.commit(b, 8, 1);
    Check(b.num_computed_tokens() == 9, "commit counts both the cached prefix and the ninth token");
    cache.release(b);
    Check(b.num_blocks() == 0 && blocks.num_free_blocks() == 3, "release returns cached and newly allocated blocks");
}

void CheckPrefillCapacity() {
    CacheManager cache(MakeBlockManagerConfig(3));
    const auto& blocks = cache.block_manager();
    Request prefix({11, 12, 13, 14});
    Check(cache.allocate(prefix, 4), "allocate the cached prefix");
    const auto prefix_block = prefix.block_ids().front();
    cache.commit(prefix, 0, 4);
    cache.release(prefix);

    Request occupied({21});
    Check(cache.allocate(occupied, 1) && occupied.block_ids().front() != prefix_block, "occupy an unrelated block");
    Request request({11, 12, 13, 14, 15, 16, 17, 18, 19});
    BatchPrefixes batch;
    const auto prefix_hits = cache.match_prefix(request, batch);
    Check(!cache.try_prepare_prefill(request, prefix_hits, 5, batch), "pinning a free prefix also consumes a free slot");
    Check(request.num_blocks() == 0 && request.num_computed_tokens() == 0 && blocks.num_free_blocks() == 2 && batch.empty(),
          "insufficient prefill capacity leaves request and pool unchanged");

    cache.release(occupied);
    Check(cache.try_prepare_prefill(request, prefix_hits, 5, batch), "prefill fits once all three blocks are available");
    Check(request.num_blocks() == 3 && request.block_ids().front() == prefix_block &&
              request.num_computed_tokens() == 0 && blocks.num_free_blocks() == 0 && batch.size() == 1,
          "prefill stages only the new full block without committing tokens");
    cache.release(request);
}

void CheckSchedulerPrefill() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    Check(!scheduler.has_unfinished_requests() && scheduler.schedule(results).batches().empty(), "new scheduler is empty");

    const auto occupied = scheduler.add_request({1, 2, 3, 4, 5}, 2).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{occupied, {}, 6}}}, results);
    scheduler.add_request({11, 12, 13, 14, 15, 16, 17, 18, 19}, 0);
    scheduler.add_request({21, 22, 23, 24, 25}, 0);
    const auto decode = scheduler.schedule(results);
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == occupied,
          "scheduler leaves a blocked request at the head without skipping it");

    scheduler.update_from_output(decode, ModelOutput{{{occupied, {}, 7}}}, results);
    const auto input = scheduler.schedule(results);
    Check(input.batches().size() == 1 && input.cu_seqlens_q() == std::vector<int>{0, 9},
          "the first prompt now fits but leaves too little space for the second");
    const auto& item = input.batches().front();
    Check(item.is_prefill() && item.kv_len() == 0 && item.block_addresses().size() == 3,
          "prefill carries the first prompt's three writable blocks and no cached history");
}

// 用占满整个池的新请求检查旧请求是否归还了所有块。
void CheckPoolReusable(Scheduler& scheduler, std::size_t num_blocks) {
    std::vector<RequestResult> results;
    Check(!scheduler.has_unfinished_requests(), "previous requests must be finished");
    const auto id = scheduler.add_request(std::vector<std::int32_t>(num_blocks * kBlockSize, 99), 0).req_id.value();
    const auto input = scheduler.schedule(results);
    Check(input.batches().size() == 1 && input.batches().front().req_id() == id &&
              input.batches().front().block_addresses().size() == num_blocks,
          "the next request must be able to use the entire pool");
    scheduler.update_from_output(input, ModelOutput{{{id, {}, std::nullopt}}}, results);
}

void CheckBatchPrefixSharing() {
    Scheduler scheduler(SchedulerConfig{2, 10}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 9}, 1).req_id.value();
    const auto b = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 10}, 2).req_id.value();

    // A 写两个满块，B 只算第九个 token。两条请求恰好占用 4 块、10 个 token。
    const auto input = scheduler.schedule(results);
    CheckInputIds(input, {0, 9, 10}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    const auto& writer = input.batches()[0];
    const auto& reader = input.batches()[1];
    const auto& x = writer.block_addresses();
    const auto& y = reader.block_addresses();
    Check(writer.kv_len() == 0 && reader.kv_len() == 8 && x.size() == 3 && y.size() == 3 &&
              x[0] == y[0] && x[1] == y[1] && x[2] != y[2],
          "share full pages but keep both tails private");
    scheduler.update_from_output(input, ModelOutput{{{b, {}, 11}, {a, {}, 12}}}, results);

    // A 已结束，C 仍能复用 B 持有的前缀。B 继续从第十个位置 decode。
    const auto c = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 13}, 0).req_id.value();
    const auto next = scheduler.schedule(results);
    Check(next.batches().size() == 2 && next.batches()[0].kv_len() == 9 && next.batches()[1].kv_len() == 8,
          "the shared prefix survives completion of its writer");
    scheduler.update_from_output(next, ModelOutput{{{b, {}, 14}, {c, {}, std::nullopt}}}, results);

    // 在 10 个 token 的预算内，用两条互不共享的请求占满归还的 4 块。
    scheduler.add_request({21, 22, 23, 24, 25}, 0);
    scheduler.add_request({31, 32, 33, 34, 35}, 0);
    Check(scheduler.schedule(results).cu_seqlens_q() == std::vector<int>{0, 5, 10},
          "finishing all readers must return all four blocks");
}

void CheckBatchPrefixPriority() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(3));
    std::vector<RequestResult> results;
    const auto warmup = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8}, 0).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{warmup, {}, std::nullopt}}}, results);

    // A 重算第二块以取 logits。B 必须使用 A 的第二块，才能把旧副本留给尾块。
    const auto a = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8}, 0).req_id.value();
    const auto b = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 9}, 0).req_id.value();
    const auto input = scheduler.schedule(results);
    Check(input.cu_seqlens_q() == std::vector<int>{0, 4, 5} &&
              input.batches()[0].block_addresses()[1] == input.batches()[1].block_addresses()[1],
          "prefer a block in the batch over an idle copy of the same prefix");
    scheduler.update_from_output(input, ModelOutput{{{a, {}, std::nullopt}, {b, {}, std::nullopt}}}, results);
    CheckPoolReusable(scheduler, 3);
}

void CheckUncommittedPrefix() {
    CacheManager cache(MakeBlockManagerConfig(4));
    Request a({1, 2, 3, 4, 5, 6, 7, 8});
    Request b({1, 2, 3, 4, 5, 6, 7, 8, 9});
    Request c({1, 2, 3, 4, 5, 6, 7, 8});
    BatchPrefixes batch;
    Check(cache.try_prepare_prefill(a, {}, 8, batch), "stage two complete blocks");
    const auto hits = cache.match_prefix(b, batch);
    Check(hits == a.block_ids() && cache.match_prefix(c, batch).size() == 1,
          "an exact multiple of the block size must still compute the last token");
    Check(cache.try_prepare_prefill(b, hits, 1, batch) && b.num_computed_tokens() == 0,
          "sharing a pending prefix must not commit it");
    Request d({11, 12, 13, 14});
    Request different_root({11, 12, 13, 14, 5, 6, 7, 8, 9});
    Check(cache.try_prepare_prefill(d, {}, 4, batch) && cache.match_prefix(different_root, batch) == d.block_ids(),
          "the same second block after a different first block must not match");
    Check(cache.match_prefix(c, {}).empty(), "other batches must not see pending blocks");
    bool rejected = false;
    try {
        cache.commit(b, 8, 1);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    Check(rejected && b.num_computed_tokens() == 0, "the reader cannot commit before its writer");
    cache.release(a);
    cache.release(b);
    cache.release(d);
    Check(cache.match_prefix(c, {}).empty() && cache.block_manager().num_free_blocks() == 4,
          "abandoning the batch must not expose unwritten KV or leak blocks");
}

void CheckSchedulerTokenBudget() {
    Scheduler scheduler(SchedulerConfig{3, 6}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4}, 2).req_id.value();
    const auto b = scheduler.add_request({5, 6, 7}, 1).req_id.value();
    const auto c = scheduler.add_request({1, 2, 3, 4, 8, 9}, 1).req_id.value();

    // A 用 4 个 token；余下 2 个放不下 B，B 不拆分也不占块。
    const auto first = scheduler.schedule(results);
    Check(first.cu_seqlens_q() == std::vector<int>{0, 4} && first.batches()[0].req_id() == a,
          "only A fits in the first step");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 10}}}, results);

    // A decode 1 + B prefill 3 + C 未命中的后缀 2 = 6。
    const auto mixed = scheduler.schedule(results);
    Check(mixed.cu_seqlens_q() == std::vector<int>{0, 1, 4, 6} && mixed.batches()[0].req_id() == a &&
              mixed.batches()[1].req_id() == b && mixed.batches()[2].req_id() == c && mixed.batches()[2].kv_len() == 4,
          "decode and uncached prefill share the step token budget");
}

void CheckChunkedPrefillOrder() {
    Scheduler scheduler(SchedulerConfig{3, 5, 3}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4, 5, 6, 7}, 1).req_id.value();
    const auto b = scheduler.add_request({11, 12}, 2).req_id.value();
    const auto first = scheduler.schedule(results);
    Check(first.cu_seqlens_q() == std::vector<int>{0, 3, 5} && !first.batches()[0].need_sample() &&
              first.batches()[0].block_addresses().size() == 1 && first.batches()[1].need_sample(),
          "allocate only the current chunk and sample only the finished prompt");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, std::nullopt}, {b, {}, 13}}}, results);

    // B 先 decode，A 续算时写满首块。C 复用这块，只剩 1 个 token 的预算。
    const auto c = scheduler.add_request({1, 2, 3, 4, 21, 22}, 0).req_id.value();
    const auto mixed = scheduler.schedule(results);
    CheckInputIds(mixed, {0, 1, 4, 5}, {13, 4, 5, 6, 21});
    const auto& batch = mixed.batches();
    Check(batch[0].req_id() == b && batch[0].is_decode() &&
              batch[1].req_id() == a && batch[1].kv_len() == 3 && batch[2].req_id() == c && batch[2].kv_len() == 4 &&
              batch[1].block_addresses().at(0) == batch[2].block_addresses().at(0),
          "schedule decode, continuing prefill and new prefill in order within the token budget");
    scheduler.update_from_output(mixed, ModelOutput{{{c, {}, std::nullopt}, {a, {}, std::nullopt}, {b, {}, 14}}}, results);
    Check(results.size() == 3 && results[2].req_id == c && results[2].status == RequestStatus::kRunning &&
              !results[2].token_id,
          "a prefill-only request stays running after a partial chunk");
    Check(!results[1].cached_prompt_tokens && results[2].cached_prompt_tokens == 4,
          "only the new request reports the shared prefix");

    const auto last = scheduler.schedule(results);
    Check(last.cu_seqlens_q() == std::vector<int>{0, 1, 2} && last.batches()[0].is_prefill() &&
              last.batches()[0].kv_len() == 6 && last.batches()[0].need_sample() && !last.batches()[1].need_sample(),
          "the last prompt token is still prefill and only A needs a sample");
    scheduler.update_from_output(last, ModelOutput{{{a, {}, 8}, {c, {}, std::nullopt}}}, results);
    Check(!scheduler.has_unfinished_requests() && results.size() == 2 && results[0].token_id == 8 &&
              results[1].status == RequestStatus::kSuccess && !results[1].token_id,
          "both requests finish but only A returns a token");
    Check(!results[1].cached_prompt_tokens, "the last chunk must not overwrite the first hit count");
}

void CheckChunkedPrefixSharing() {
    Scheduler scheduler(SchedulerConfig{2, 9, 5}, MakeBlockManagerConfig(3));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 9}, 1).req_id.value();
    const auto b = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 10}, 1).req_id.value();

    // A 只算前 5 个 token。第二块虽然已有哈希，但本轮写不满，B 不能命中。
    const auto first = scheduler.schedule(results);
    Check(first.cu_seqlens_q() == std::vector<int>{0, 5, 9} && first.batches()[1].kv_len() == 4 &&
              first.batches()[0].block_addresses().at(1) != first.batches()[1].block_addresses().at(1),
          "only the first full block can be shared");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, std::nullopt}, {b, {}, std::nullopt}}}, results);

    // 池中 3 块已全部占用。取消 A 后，B 仍持有首块，并能拿到最后一块。
    scheduler.cancel(a);
    const auto last = scheduler.schedule(results);
    Check(last.batches().size() == 1 && last.batches()[0].req_id() == b && last.batches()[0].kv_len() == 8 &&
              last.batches()[0].block_addresses().size() == 3 && last.batches()[0].need_sample() &&
              last.batches()[0].block_addresses()[0] == first.batches()[1].block_addresses().at(0),
          "cancelling the writer must release its private block without losing the shared prefix");
    scheduler.update_from_output(last, ModelOutput{{{b, {}, 11}}}, results);
    Check(!scheduler.has_unfinished_requests(), "the surviving reader completes normally");
}

void CheckPrefixHitBetweenChunks() {
    Scheduler scheduler(SchedulerConfig{2, 8, 4}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 9}, 1).req_id.value();
    const auto b = scheduler.add_request({1, 2, 3, 4, 5, 6, 7, 8, 10}, 1).req_id.value();

    // 首轮 A 写第一块，B 复用第一块并写第二块。
    const auto first = scheduler.schedule(results);
    Check(first.cu_seqlens_q() == std::vector<int>{0, 4, 8} && first.batches()[1].kv_len() == 4,
          "B can spend its full chunk on the second block");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, std::nullopt}, {b, {}, std::nullopt}}}, results);

    // 次轮 A 命中 B 刚写完的第二块，两条请求都只算最后一个 token。
    const auto last = scheduler.schedule(results);
    const auto& batch = last.batches();
    Check(last.cu_seqlens_q() == std::vector<int>{0, 1, 2} && batch[0].kv_len() == 8 && batch[1].kv_len() == 8 &&
              batch[0].block_addresses().at(1) == batch[1].block_addresses().at(1),
          "A reuses the second block published by B between chunks");
    scheduler.update_from_output(last, ModelOutput{{{a, {}, 11}, {b, {}, 12}}}, results);
    Check(!scheduler.has_unfinished_requests(), "both requests finish after their private tails");
}

void CheckChunkedReplay() {
    Scheduler scheduler(SchedulerConfig{2, 6, 3}, MakeBlockManagerConfig(2));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3}, 3).req_id.value();
    const auto b = scheduler.add_request({11, 12, 13}, 3).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{a, {}, 4}, {b, {}, 14}}}, results);
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{a, {}, 5}, {b, {}, 15}}}, results);

    // 两个块都已写满。A 需要新块，抢占 B 并覆盖它的前缀。
    const auto decode = scheduler.schedule(results);
    Check(results.size() == 1 && results[0].req_id == b && results[0].status == RequestStatus::kWaiting,
          "A preempts B at the block boundary");
    scheduler.update_from_output(decode, ModelOutput{{{a, {}, 6}}}, results);

    const auto replay = scheduler.schedule(results);
    Check(replay.cu_seqlens_q() == std::vector<int>{0, 3} && !replay.batches()[0].need_sample(),
          "the original prompt alone does not complete replay");
    scheduler.update_from_output(replay, ModelOutput{{{b, {}, std::nullopt}}}, results);
    Check(results.size() == 1 && !results[0].token_id, "replay must not emit another token");
    const auto tail = scheduler.schedule(results);
    CheckInputIds(tail, {0, 2}, {14, 15});
    Check(tail.batches()[0].is_prefill() && tail.batches()[0].kv_len() == 3 && tail.batches()[0].need_sample(),
          "recomputing multiple generated tokens is still prefill");
    scheduler.update_from_output(tail, ModelOutput{{{b, {}, 16}}}, results);
    Check(!scheduler.has_unfinished_requests() && results.size() == 1 && results.front().token_id == 16,
          "replay must not extend the generation limit");
}

void CheckPreemptedPrefill() {
    Scheduler scheduler(SchedulerConfig{2, 4, 3}, MakeBlockManagerConfig(2));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3}, 3).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{a, {}, 4}}}, results);

    // B 只完成首个 chunk，尚未采样。下一轮 A 需要它的块。
    const auto b = scheduler.add_request({11, 12, 13, 14, 15}, 0).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{a, {}, 5}, {b, {}, std::nullopt}}}, results);
    Check(results.size() == 2 && results[1].req_id == b && !results[1].token_id, "B starts prefill without sampling");
    Check(results[1].cached_prompt_tokens == 0, "B reports a cache miss on its first chunk");
    const auto decode = scheduler.schedule(results);
    Check(results.size() == 1 && results[0].req_id == b && results[0].status == RequestStatus::kWaiting,
          "decode can preempt an unfinished prefill");
    scheduler.update_from_output(decode, ModelOutput{{{a, {}, 6}}}, results);

    const auto replay = scheduler.schedule(results);
    Check(replay.cu_seqlens_q() == std::vector<int>{0, 3} && replay.batches()[0].kv_len() == 0,
          "B restarts from the first chunk after losing its partial block");
    scheduler.update_from_output(replay, ModelOutput{{{b, {}, std::nullopt}}}, results);
    Check(!results.back().cached_prompt_tokens, "preemption before sampling must not report the prefix twice");
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{b, {}, std::nullopt}}}, results);
    Check(!scheduler.has_unfinished_requests(), "prefill-only replay must finish after the final chunk");
}

void CheckOversizedPrefill() {
    Scheduler scheduler(SchedulerConfig{2, 6}, MakeBlockManagerConfig(8));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({1, 2, 3, 4}, 1).req_id.value();
    const auto b = scheduler.add_request({1, 2, 3, 4, 5, 6, 7}, 1).req_id.value();
    const auto c = scheduler.add_request({11, 12, 13, 14, 15, 16, 17}, 1);
    Check(c.status == RequestStatus::kWaiting && c.req_id.has_value(), "admission starts in Waiting");
    const auto d = scheduler.add_request({21}, 1).req_id.value();

    // B 原本要算 7 个 token；A 执行后，B 只需算未命中的 3 个。
    const auto first = scheduler.schedule(results);
    Check(first.batches().size() == 1 && first.batches()[0].req_id() == a, "oversized prefill must not abort A");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 8}}}, results);
    const auto next = scheduler.schedule(results);
    Check(next.cu_seqlens_q() == std::vector<int>{0, 3} && next.batches()[0].req_id() == b,
          "deferred prefill retries with the newly published prefix");
    scheduler.update_from_output(next, ModelOutput{{{b, {}, 8}}}, results);

    // C 没有命中，整轮预算也装不下；跳过它后，同一轮就能调度 D。
    const auto last = scheduler.schedule(results);
    Check(last.batches().size() == 1 && last.batches()[0].req_id() == d, "failed prefill must not block D");
    scheduler.update_from_output(last, ModelOutput{{{d, {}, 22}}}, results);
    Check(results.size() == 2 && results[0].req_id == c.req_id && results[0].status == RequestStatus::kError &&
              !results[0].token_id && results[0].error_message.find("max_batched_tokens") != std::string::npos &&
              results[1].req_id == d && results[1].status == RequestStatus::kSuccess && results[1].token_id == 22,
          "one step reports the failed prefill and the successful request behind it");
    Check(!scheduler.has_unfinished_requests(), "only the oversized request was rejected");
}

void CheckSchedulerUpdateFromOutput() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(3));
    std::vector<RequestResult> results;
    const auto generate_id = scheduler.add_request({11, 12, 13}, 2).req_id.value();
    const auto prefill_id = scheduler.add_request({21, 22, 23, 24}, 0).req_id.value();

    const auto prefill = scheduler.schedule(results);
    Check(prefill.batches().size() == 2 && prefill.batches()[0].need_sample() && !prefill.batches()[1].need_sample(),
          "prefill only samples for the generating request");
    scheduler.update_from_output(prefill, ModelOutput{{{prefill_id, {}, std::nullopt}, {generate_id, {}, 14}}}, results);

    const auto prefill_probe = scheduler.add_request({21, 22, 23, 24, 25}, 0).req_id.value();
    const auto decode = scheduler.schedule(results);
    CheckInputIds(decode, {0, 1, 2}, {14, 25});
    Check(decode.batches()[1].req_id() == prefill_probe && decode.batches()[1].kv_len() == 4,
          "new prefill reuses the completed prefill-only request's block");
    const auto& item = decode.batches().front();
    Check(item.req_id() == generate_id && item.is_decode() && item.kv_len() == 3 && item.num_input_tokens() == 1,
          "decode starts at the committed progress with the token sampled for its request ID");
    scheduler.update_from_output(decode, ModelOutput{{{generate_id, {}, 15}, {prefill_probe, {}, std::nullopt}}}, results);
    Check(!scheduler.has_unfinished_requests(), "both requests finish at their token limits");

    const auto decode_probe = scheduler.add_request({11, 12, 13, 14, 15}, 0).req_id.value();
    const auto replay = scheduler.schedule(results);
    Check(replay.batches().size() == 1 && replay.batches()[0].req_id() == decode_probe &&
              replay.batches()[0].kv_len() == 4,
          "new prefill reuses the block just completed by decode");
    scheduler.update_from_output(replay, ModelOutput{{{decode_probe, {}, std::nullopt}}}, results);
    CheckPoolReusable(scheduler, 3);
}

void CheckSchedulerEos() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(2));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({11}, 3).req_id.value();
    const auto b = scheduler.add_request({2, 21}, 3).req_id.value();

    // A 在 prefill 采到 EOS；B 的 prompt 含 EOS，但采出的是普通 token。
    const auto prefill = scheduler.schedule(results);
    scheduler.update_from_output(prefill, ModelOutput{{{a, {}, 2, true}, {b, {}, 22}}}, results);
    Check(results.size() == 2 && results[0].req_id == a && results[0].status == RequestStatus::kSuccess &&
              !results[0].token_id && results[1].req_id == b && results[1].status == RequestStatus::kRunning &&
              results[1].token_id == 22,
          "only the sampled EOS ends its request");

    const auto decode = scheduler.schedule(results);
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == b, "only B is scheduled for decode");
    scheduler.update_from_output(decode, ModelOutput{{{b, {}, 2, true}}}, results);
    Check(results.size() == 1 && results[0].status == RequestStatus::kSuccess && !results[0].token_id,
          "decode EOS returns completion without a token");
    CheckPoolReusable(scheduler, 2);
}

void CheckSchedulerCancel() {
    Scheduler scheduler(SchedulerConfig{3}, MakeBlockManagerConfig(2));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({11}, 2).req_id.value();
    const auto b = scheduler.add_request({21}, 2).req_id.value();
    const auto c = scheduler.add_request({31}, 1).req_id.value();
    const auto d = scheduler.add_request({41}, 1).req_id.value();

    const auto first = scheduler.schedule(results);
    Check(first.batches().size() == 2 && first.batches()[0].req_id() == a && first.batches()[1].req_id() == b,
          "A and B occupy the pool; C and D must wait");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 12}, {b, {}, 22}}}, results);

    scheduler.cancel(c);
    scheduler.cancel(a);
    scheduler.cancel(a);

    const auto next = scheduler.schedule(results);
    const auto& batch = next.batches();
    Check(batch.size() == 2 && batch[0].req_id() == b && batch[0].is_decode() &&
              batch[1].req_id() == d && batch[1].is_prefill(),
          "B continues decoding and D uses the freed block; neither cancelled request returns");
    scheduler.update_from_output(next, ModelOutput{{{b, {}, 23}, {d, {}, 42}}}, results);
    CheckPoolReusable(scheduler, 2);
}

void CheckSchedulerBatchCancel() {
    Scheduler scheduler(SchedulerConfig{3}, MakeBlockManagerConfig(3));
    std::vector<RequestResult> results;
    const auto a = scheduler.add_request({11}, 2).req_id.value();
    const auto b = scheduler.add_request({21}, 2).req_id.value();
    const auto c = scheduler.add_request({31}, 2).req_id.value();
    const auto first = scheduler.schedule(results);
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 12}, {b, {}, 22}, {c, {}, 32}}}, results);
    const auto d = scheduler.add_request({41}, 1).req_id.value();
    const auto e = scheduler.add_request({51}, 1).req_id.value();
    const auto f = scheduler.add_request({61}, 1).req_id.value();

    Check(scheduler.cancel(std::vector<RequestId>{}).empty(), "empty cancellation must be a no-op");
    const std::vector<RequestId> ids{e, b, a, e};
    std::unordered_set<RequestId> expected{a, b, e};
    for (const auto& result : scheduler.cancel(ids)) {
        Check(result.status == RequestStatus::kCancelled && !result.token_id && expected.erase(result.req_id.value()) == 1,
              "each cancelled request must report exactly one terminal result");
    }
    Check(expected.empty() && scheduler.cancel(ids).empty(), "cancel both queues and ignore requests already removed");

    // C 继续 decode，D 和 F 按原顺序使用 A、B 归还的两个块。
    const auto next = scheduler.schedule(results);
    const auto& batch = next.batches();
    Check(batch.size() == 3 && batch[0].req_id() == c && batch[0].is_decode() &&
              batch[1].req_id() == d && batch[2].req_id() == f,
          "C continues decoding while D and F reuse the released KV blocks in order");
    scheduler.update_from_output(next, ModelOutput{{{c, {}, 33}, {d, {}, 42}, {f, {}, 62}}}, results);
    CheckPoolReusable(scheduler, 3);
}

void CheckSchedulerReservesFirstDecodeSlot() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(2));
    std::vector<RequestResult> results;
    const auto first_id = scheduler.add_request({11, 12, 13, 14}, 2).req_id.value();
    const auto second_id = scheduler.add_request({21, 22, 23, 24}, 2).req_id.value();

    for (const auto id : {first_id, second_id}) {
        const auto prefill = scheduler.schedule(results);
        Check(prefill.batches().size() == 1 && prefill.batches().front().req_id() == id &&
                  prefill.batches().front().is_prefill() && prefill.batches().front().block_addresses().size() == 2,
              "prefill reserves the next decode block before admitting another request");
        scheduler.update_from_output(prefill, ModelOutput{{{id, {}, 31}}}, results);

        const auto decode = scheduler.schedule(results);
        Check(decode.batches().size() == 1 && decode.batches().front().req_id() == id &&
                  decode.batches().front().is_decode() && decode.batches().front().kv_len() == 4,
              "decode can use the reserved block while the pool is full");
        scheduler.update_from_output(decode, ModelOutput{{{id, {}, 32}}}, results);
    }
    CheckPoolReusable(scheduler, 2);
}

void CheckSchedulerPreemptsAndReplays() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(4));
    std::vector<RequestResult> results;
    const auto first_id = scheduler.add_request({11, 12, 13, 14}, 6).req_id.value();
    const auto second_id = scheduler.add_request({21, 22, 23, 24}, 6).req_id.value();
    const auto waiting_id = scheduler.add_request({51, 52, 53, 54, 55}, 0).req_id.value();

    for (std::int32_t step = 0; step < 5; ++step) {
        const auto input = scheduler.schedule(results);
        Check(input.batches().size() == 2, "both requests advance until the next block boundary");
        scheduler.update_from_output(input, ModelOutput{{{first_id, {}, 31 + step}, {second_id, {}, 41 + step}}}, results);
    }

    const auto decode = scheduler.schedule(results);
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == first_id &&
              decode.batches().front().kv_len() == 8,
          "the first request crosses the block boundary after preempting the tail");
    Check(results.size() == 1 && results[0].req_id == second_id && results[0].status == RequestStatus::kWaiting &&
              !results[0].token_id,
          "preemption returns the running request to Waiting without repeating its token");
    scheduler.update_from_output(decode, ModelOutput{{{first_id, {}, 36}}}, results);

    const auto replay = scheduler.schedule(results);
    Check(replay.batches().size() == 1, "the preempted request takes priority over waiting requests");
    const auto& item = replay.batches().front();
    Check(item.req_id() == second_id && item.is_prefill() && item.kv_len() == 0 && item.num_input_tokens() == 9,
          "replay includes the prompt and previously sampled tokens after prefix eviction");
    CheckInputIds(replay, {0, 9}, {21, 22, 23, 24, 41, 42, 43, 44, 45});
    scheduler.update_from_output(replay, ModelOutput{{{second_id, {}, 46}}}, results);

    const auto next = scheduler.schedule(results);
    Check(next.batches().size() == 1 && next.batches().front().req_id() == waiting_id,
          "the resumed request still finishes at its original generation limit");
    scheduler.update_from_output(next, ModelOutput{{{waiting_id, {}, std::nullopt}}}, results);
    CheckPoolReusable(scheduler, 4);
}

void CheckSchedulerPreemptsCurrentTail() {
    Scheduler scheduler(SchedulerConfig{2}, MakeBlockManagerConfig(3));
    std::vector<RequestResult> results;
    const auto first_id = scheduler.add_request({11, 12, 13, 14}, 3).req_id.value();
    const auto second_id = scheduler.add_request({21, 22, 23}, 3).req_id.value();

    for (std::int32_t step = 0; step < 2; ++step) {
        const auto input = scheduler.schedule(results);
        Check(input.batches().size() == 2, "both requests fit before the tail needs another block");
        scheduler.update_from_output(input, ModelOutput{{{first_id, {}, 31 + step}, {second_id, {}, 41 + step}}}, results);
        if (step == 0) Check(results.back().cached_prompt_tokens == 0, "First prefill reports a cache miss");
    }

    const auto decode = scheduler.schedule(results);
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == first_id,
          "the blocked tail preempts itself without removing the request already in the batch");
    scheduler.update_from_output(decode, ModelOutput{{{first_id, {}, 33}}}, results);

    const auto replay = scheduler.schedule(results);
    Check(replay.batches().size() == 1, "the tail is readmitted for replay");
    const auto& item = replay.batches().front();
    CheckInputIds(replay, {0, 1}, {42});
    Check(item.req_id() == second_id && item.kv_len() == 4 && item.num_input_tokens() == 1,
          "replay reuses a cached block that includes a generated token");
    scheduler.update_from_output(replay, ModelOutput{{{second_id, {}, 43}}}, results);
    Check(!results.back().cached_prompt_tokens, "Replaying a generated prefix must not change the first hit count");
    CheckPoolReusable(scheduler, 3);
}

#ifdef ENABLE_SERVER_STATS
void CheckMetricPublication() {
    BlockManager blocks(MakeBlockManagerConfig(8));
    profile::Metrics metrics(true);
    profile::SchedulerMetrics writer(&metrics);
    writer.publish(1, 0, blocks);

    // 在两个发布点之间读一次：计数与队列必须还停留在上一轮。
    writer.prefill(14, 16);
    const auto before = metrics.snapshot();
    Check(before.waiting == 1 && before.running == 0 && before.prefill == 0 && before.prefix_hits == 0,
          "No change should leak before the batch is published");
    writer.scheduled(writer.now(), 1, {});
    writer.publish(0, 1, blocks);
    const auto scheduled = metrics.snapshot();
    Check(scheduled.running == 1 && scheduled.batch_size == 1 && scheduled.prefill == 14 && scheduled.prefix_hits == 16,
          "The 30-token prompt and its 16 hits must land in the same window");

    // 模拟回填中途失败，尚未发布的 token 和延迟不能混入最后一次有效快照。
    writer.generated();
#ifdef ENABLE_METRICS
    writer.latency(std::chrono::milliseconds(2), true);
#endif
    metrics.stopped(/*failed=*/true, 0);
    const auto stopped = metrics.snapshot();
    Check(!stopped.engine_up && stopped.engine_failures == 1 && !stopped.running && !stopped.waiting &&
              !stopped.batch_size && !stopped.generated && stopped.prefill == 14 && stopped.prefix_hits == 16,
          "A failed engine must retain committed counters but not live requests or partial output");
#ifdef ENABLE_METRICS
    const auto report = metrics.render_prometheus();
    Check(report.find("mini_infer_engine_up 0\n") != std::string::npos &&
              report.find("mini_infer_engine_failures_total 1\n") != std::string::npos &&
              report.find("mini_infer_ttft_seconds_count 0\n") != std::string::npos &&
              report.find("mini_infer_ttft_seconds_sum 0\n") != std::string::npos &&
              report.find("mini_infer_kv_blocks_used") == std::string::npos,
          "Failed engines must not export stale KV usage or incomplete histogram samples");
#endif
}
#endif

void CheckSchedulerLimitsDecodeToPoolCapacity() {
    Scheduler scheduler(SchedulerConfig{1}, MakeBlockManagerConfig(1));
    std::vector<RequestResult> results;
    const auto id = scheduler.add_request({11, 12, 13}, 3).req_id.value();
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{id, {}, 14}}}, results);
    scheduler.update_from_output(scheduler.schedule(results), ModelOutput{{{id, {}, 15}}}, results);

    Check(!scheduler.has_unfinished_requests(), "decode stops after the last sample that fits the pool");
}

void CheckSchedulerSubmissionLimit() {
    Scheduler scheduler(SchedulerConfig{1}, MakeBlockManagerConfig(1));
    std::vector<RequestResult> results;
    const auto rejected = scheduler.add_request({1, 2, 3, 4, 5}, 1);
    Check(rejected.status == RequestStatus::kError && !rejected.req_id &&
              rejected.error_message == "Prompt exceeds KV cache capacity" && !scheduler.has_unfinished_requests(),
          "prompt larger than the pool returns the cause and never enters the queue");
    const auto id = scheduler.add_request({1, 2, 3, 4}, 3).req_id.value();
    const auto input = scheduler.schedule(results);
    scheduler.update_from_output(input, ModelOutput{{{id, {}, 5}}}, results);
    CheckPoolReusable(scheduler, 1);
}

} // namespace

int main() {
    try {
        CheckBlockBudget();
        CheckBlockAllocation();
        CheckBlockPinAndEviction();
        CheckDuplicateBlockEviction();
        CheckRequestAllocation();
        CheckRequestPrefixReuse();
        CheckPrefillCapacity();
        CheckSchedulerPrefill();
        CheckBatchPrefixSharing();
        CheckBatchPrefixPriority();
        CheckUncommittedPrefix();
        CheckSchedulerTokenBudget();
        CheckChunkedPrefillOrder();
        CheckChunkedPrefixSharing();
        CheckPrefixHitBetweenChunks();
        CheckChunkedReplay();
        CheckPreemptedPrefill();
        CheckOversizedPrefill();
        CheckSchedulerUpdateFromOutput();
        CheckSchedulerEos();
        CheckSchedulerCancel();
        CheckSchedulerBatchCancel();
        CheckSchedulerReservesFirstDecodeSlot();
        CheckSchedulerPreemptsAndReplays();
        CheckSchedulerPreemptsCurrentTail();
#ifdef ENABLE_SERVER_STATS
        CheckMetricPublication();
#endif
        CheckSchedulerLimitsDecodeToPoolCapacity();
        CheckSchedulerSubmissionLimit();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
