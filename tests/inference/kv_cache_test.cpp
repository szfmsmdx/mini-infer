#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "inference/block_manager.h"
#include "inference/cache_manager.h"
#include "inference/request.h"
#include "inference/scheduler.h"
#include "inference/worker.h"

namespace {

using namespace mtensor;

constexpr std::size_t kBlockSize = 4;
constexpr int kNumLayers = 2;
constexpr int kKvWidth = 3;
constexpr auto kBlockBytes = 2 * kBlockSize * kNumLayers * kKvWidth * dtype_size(Dtype::kFloat32);

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

BlockManager MakeBlockPool(std::size_t num_blocks) {
    return BlockManager(num_blocks * kBlockBytes, kBlockSize, kNumLayers, kKvWidth, Dtype::kFloat32, Device::kCPU);
}

void CheckBlockBudget() {
    // 固定 F 和 P，不依赖运行测试时机器还剩多少内存。
    const auto budget = [](std::size_t free) { return ComputeKVCacheBudget(free, 1024, 0.5); };
    Check(budget(1024 + 6 * kBlockBytes + 2) == 3 * kBlockBytes + 1, "ratio applies after subtracting peak");
    Check(budget(1023) == 0 && budget(1024) == 0, "no remaining memory must not underflow");
    Check(budget(1031) == 3, "fractional budget rounds down to whole bytes");
    Check(ComputeKVCacheBudget(1031, 1024, 1.0) == 7, "ratio one keeps all remaining bytes");
    const auto make_pool = [&](std::size_t free) {
        return BlockManager(budget(free), kBlockSize, kNumLayers, kKvWidth, Dtype::kFloat32, Device::kCPU);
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
    auto blocks = MakeBlockPool(2);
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
    auto blocks = MakeBlockPool(1);
    const auto allocated = blocks.allocate_block(1);
    Check(allocated && allocated->size() == 1, "allocate the block to publish");
    const auto id = allocated->front();
    const std::vector<std::int32_t> tokens{11, 12, 13, 14};
    blocks.publish_block(id, std::nullopt, tokens);
    blocks.release_block(id);

    std::int64_t prefix_hash = -1;
    Check(blocks.match_block(prefix_hash, tokens) == id && prefix_hash != -1 && blocks.num_free_blocks() == 1,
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
    prefix_hash = -1;
    Check(!blocks.match_block(prefix_hash, tokens) && prefix_hash == -1, "reallocation removes the old prefix index");
    blocks.release_block(reused->front());
}

void CheckRequestAllocation() {
    auto blocks = MakeBlockPool(2);
    CacheManager cache(blocks);
    Request a({11, 12, 13, 14, 15});
    Request b({21});

    Check(cache.allocate(a, 3) && a.num_blocks() == 1, "three tokens use one block");
    Check(cache.allocate(a, 3) && blocks.num_free_blocks() == 1, "repeating an allocation does not take another block");
    Check(a.num_computed_tokens() == 0, "allocation does not advance compute progress");
    a.mark_tokens_computed(3);
    Check(cache.allocate(b, 1) && blocks.num_free_blocks() == 0, "second request fills the pool");

    Check(cache.allocate(a, 1) && a.num_blocks() == 1, "a full pool still allows writing to the tail block");
    a.mark_tokens_computed(1);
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
    auto blocks = MakeBlockPool(3);
    CacheManager cache(blocks);
    Request a({11, 12, 13, 14, 21, 22, 23, 24, 31});
    Request b({11, 12, 13, 14, 21, 22, 23, 24, 99});

    // 只模拟前向结束后的进度，不依赖 GPT 或 Attention。
    Check(cache.allocate(a, 7) && a.num_blocks() == 2, "allocate two blocks for the first chunk");
    a.mark_tokens_computed(7);
    cache.publish(a, 0);
    const auto first_hit = cache.get_computed_blocks(b);
    Check(first_hit.size() == 1, "a partially computed tail block must not be published");

    Check(cache.allocate(a, 2), "allocate the next chunk");
    a.mark_tokens_computed(2);
    cache.publish(a, 7);
    cache.release(a);
    const auto prefix_hits = cache.get_computed_blocks(b);
    Check(prefix_hits.size() == 2 && prefix_hits.front() == first_hit.front() && blocks.num_free_blocks() == 3 &&
              b.num_blocks() == 0 && b.num_computed_tokens() == 0,
          "query finds the released prefix in order without taking ownership");

    const Request exact_prefix({11, 12, 13, 14, 21, 22, 23, 24});
    Check(cache.get_computed_blocks(exact_prefix) == first_hit, "prefix lookup leaves the final prompt token to compute");

    cache.pin(b, prefix_hits);
    Check(b.num_blocks() == 2 && b.num_computed_tokens() == 8 && blocks.num_free_blocks(prefix_hits) == 0 &&
              blocks.num_free_blocks() == 1,
          "pin attaches the two cached blocks and counts eight computed tokens");
    Check(cache.allocate(b, 1) && b.num_blocks() == 3 && b.num_computed_tokens() == 8 && blocks.num_free_blocks() == 0,
          "allocate adds one new block without counting the ninth token as computed");
    cache.release(b);
    Check(b.num_blocks() == 0 && blocks.num_free_blocks() == 3, "release returns cached and newly allocated blocks");
}

void CheckPrefillCapacity() {
    auto blocks = MakeBlockPool(3);
    CacheManager cache(blocks);
    Request prefix({11, 12, 13, 14});
    Check(cache.allocate(prefix, 4), "allocate the cached prefix");
    const auto prefix_block = prefix.block_ids().front();
    prefix.mark_tokens_computed(4);
    cache.publish(prefix, 0);
    cache.release(prefix);

    const auto occupied = blocks.allocate_block(1);
    Check(occupied.has_value() && occupied->front() != prefix_block, "occupy an unrelated block");
    Request request({11, 12, 13, 14, 15, 16, 17, 18, 19});
    const auto prefix_hits = cache.get_computed_blocks(request);
    Check(!cache.try_prepare_prefill(request, prefix_hits), "pinning a free prefix also consumes a free slot");
    Check(request.num_blocks() == 0 && request.num_computed_tokens() == 0 && blocks.num_free_blocks() == 2,
          "insufficient prefill capacity leaves request and pool unchanged");

    blocks.release_block(occupied->front());
    Check(cache.try_prepare_prefill(request, prefix_hits), "prefill fits once all three blocks are available");
    Check(request.num_blocks() == 3 && request.block_ids().front() == prefix_block &&
              request.num_computed_tokens() == 4 && blocks.num_free_blocks() == 0,
          "prefill keeps the cached prefix and only counts its tokens as computed");
    cache.release(request);
}

void CheckSchedulerPrefill() {
    auto blocks = MakeBlockPool(4);
    Scheduler scheduler(blocks, 1);
    Check(!scheduler.has_unfinished_requests() && scheduler.schedule().batches().empty(), "new scheduler is empty");

    const auto occupied = blocks.allocate_block(2);
    Check(occupied.has_value(), "hold two blocks so only the second waiting prompt could fit");
    scheduler.add_request(Request({11, 12, 13, 14, 15, 16, 17, 18, 19}));
    scheduler.add_request(Request({21}));
    Check(scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 2, "adding work takes no blocks");
    Check(scheduler.schedule().batches().empty() && blocks.num_free_blocks() == 2,
          "scheduler leaves a blocked request at the head without skipping it");

    for (auto id : *occupied) blocks.release_block(id);
    const auto input = scheduler.schedule();
    Check(input.batches().size() == 1 && input.cu_seqlens_q() == std::vector<int>{0, 9},
          "the first prompt now fits and the batch limit keeps out the second");
    const auto& item = input.batches().front();
    Check(item.is_prefill() && item.kv_len() == 0 && item.block_addresses().size() == 3 &&
              blocks.num_free_blocks() == 1,
          "prefill carries the first prompt's three writable blocks and no cached history");
}

void CheckSchedulerTokenBudget() {
    auto blocks = MakeBlockPool(8);
    Scheduler scheduler(blocks, 3, 6);
    const auto a = scheduler.add_request({1, 2, 3, 4}, 2);
    const auto b = scheduler.add_request({5, 6, 7}, 1);
    const auto c = scheduler.add_request({1, 2, 3, 4, 8, 9}, 1);

    // A 用 4 个 token；余下 2 个放不下 B，B 不拆分也不占块。
    const auto first = scheduler.schedule();
    Check(first.cu_seqlens_q() == std::vector<int>{0, 4} && first.batches()[0].req_id() == a &&
              blocks.num_free_blocks() == 6, "deferred prefill must not take KV blocks");
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 10}}});

    // A decode 1 + B prefill 3 + C 未命中的后缀 2 = 6。
    const auto mixed = scheduler.schedule();
    Check(mixed.cu_seqlens_q() == std::vector<int>{0, 1, 4, 6} && mixed.batches()[0].req_id() == a &&
              mixed.batches()[1].req_id() == b && mixed.batches()[2].req_id() == c && mixed.batches()[2].kv_len() == 4,
          "decode and uncached prefill share the step token budget");
}

void CheckSchedulerUpdateFromOutput() {
    auto blocks = MakeBlockPool(2);
    CacheManager cache(blocks);
    Scheduler scheduler(blocks, 2);
    Request generate({11, 12, 13}, 2);
    Request prefill_only({21, 22, 23, 24});
    const auto generate_id = generate.req_id();
    const auto prefill_id = prefill_only.req_id();
    scheduler.add_request(std::move(generate));
    scheduler.add_request(std::move(prefill_only));

    const auto prefill = scheduler.schedule();
    Check(prefill.batches().size() == 2 && prefill.batches()[0].need_sample() && !prefill.batches()[1].need_sample(),
          "prefill only samples for the generating request");
    scheduler.update_from_output(prefill, ModelOutput{{{prefill_id, {}, std::nullopt}, {generate_id, {}, 14}}});

    Request prefill_probe({21, 22, 23, 24, 25});
    Request decode_probe({11, 12, 13, 14, 15});
    Check(blocks.num_free_blocks() == 1 && cache.get_computed_blocks(prefill_probe).size() == 1,
          "prefill-only requests publish their full block and return it to the pool");
    Check(cache.get_computed_blocks(decode_probe).empty(), "prefill must not publish a partially filled block");

    const auto decode = scheduler.schedule();
    Check(decode.batches().size() == 1, "only the generating request remains");
    const auto& item = decode.batches().front();
    Check(item.req_id() == generate_id && item.is_decode() && item.kv_len() == 3 && item.num_input_tokens() == 1 &&
              *static_cast<const std::int32_t*>(item.input_ids().data_ptr()) == 14,
          "decode starts at the committed progress with the token sampled for its request ID");
    scheduler.update_from_output(decode, ModelOutput{{{generate_id, {}, 15}}});

    Check(!scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 2,
          "reaching the token budget finishes the request and returns its block");
    Check(cache.get_computed_blocks(decode_probe).size() == 1, "decode publishes the block it just completed");
}

void CheckSchedulerCancel() {
    auto blocks = MakeBlockPool(2);
    Scheduler scheduler(blocks, 3);
    const auto a = scheduler.add_request({11}, 2);
    const auto b = scheduler.add_request({21}, 2);
    const auto c = scheduler.add_request({31}, 1);
    const auto d = scheduler.add_request({41}, 1);

    const auto first = scheduler.schedule();
    scheduler.update_from_output(first, ModelOutput{{{a, {}, 12}, {b, {}, 22}}});
    Check(blocks.num_free_blocks() == 0, "A and B occupy the pool; C and D must wait");

    scheduler.cancel(c);
    Check(blocks.num_free_blocks() == 0, "cancelling a waiting request must not release another request's block");
    scheduler.cancel(a);
    scheduler.cancel(a);
    Check(blocks.num_free_blocks() == 1, "cancelling A twice must release only its block");

    const auto next = scheduler.schedule();
    const auto& batch = next.batches();
    Check(batch.size() == 2 && batch[0].req_id() == b && batch[0].is_decode() &&
              batch[1].req_id() == d && batch[1].is_prefill(),
          "B continues decoding and D uses the freed block; neither cancelled request returns");
    scheduler.update_from_output(next, ModelOutput{{{b, {}, 23}, {d, {}, 42}}});
    Check(!scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 2, "surviving requests finish normally");
}

void CheckSchedulerReservesFirstDecodeSlot() {
    auto blocks = MakeBlockPool(2);
    Scheduler scheduler(blocks, 2);
    Request first({11, 12, 13, 14}, 2);
    Request second({21, 22, 23, 24}, 2);
    const auto first_id = first.req_id();
    const auto second_id = second.req_id();
    scheduler.add_request(std::move(first));
    scheduler.add_request(std::move(second));

    for (const auto id : {first_id, second_id}) {
        const auto prefill = scheduler.schedule();
        Check(prefill.batches().size() == 1 && prefill.batches().front().req_id() == id &&
                  prefill.batches().front().is_prefill() && blocks.num_free_blocks() == 0,
              "prefill reserves the next decode block before admitting another request");
        scheduler.update_from_output(prefill, ModelOutput{{{id, {}, 31}}});

        const auto decode = scheduler.schedule();
        Check(decode.batches().size() == 1 && decode.batches().front().req_id() == id &&
                  decode.batches().front().is_decode() && decode.batches().front().kv_len() == 4,
              "decode can use the reserved block while the pool is full");
        scheduler.update_from_output(decode, ModelOutput{{{id, {}, 32}}});
        Check(blocks.num_free_blocks() == 2, "finished request returns its blocks");
    }
    Check(!scheduler.has_unfinished_requests(), "both admitted requests finish in FIFO order");
}

void CheckSchedulerPreemptsAndReplays() {
    auto blocks = MakeBlockPool(4);
    Scheduler scheduler(blocks, 2);
    Request first({11, 12, 13, 14}, 6);
    Request second({21, 22, 23, 24}, 6);
    Request waiting({51, 52, 53, 54, 55});
    const auto first_id = first.req_id();
    const auto second_id = second.req_id();
    const auto waiting_id = waiting.req_id();
    scheduler.add_request(std::move(first));
    scheduler.add_request(std::move(second));
    scheduler.add_request(std::move(waiting));

    for (std::int32_t step = 0; step < 5; ++step) {
        const auto input = scheduler.schedule();
        Check(input.batches().size() == 2, "both requests advance until the next block boundary");
        scheduler.update_from_output(input, ModelOutput{{{first_id, {}, 31 + step}, {second_id, {}, 41 + step}}});
    }

    const auto decode = scheduler.schedule();
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == first_id &&
              decode.batches().front().kv_len() == 8,
          "the first request crosses the block boundary after preempting the tail");
    scheduler.update_from_output(decode, ModelOutput{{{first_id, {}, 36}}});

    const auto replay = scheduler.schedule();
    Check(replay.batches().size() == 1, "the preempted request takes priority over waiting requests");
    const auto& item = replay.batches().front();
    Check(item.req_id() == second_id && item.is_prefill() && item.kv_len() == 0 && item.num_input_tokens() == 9,
          "replay includes the prompt and previously sampled tokens after prefix eviction");
    const auto* tokens = static_cast<const std::int32_t*>(item.input_ids().data_ptr());
    Check(tokens[4] == 41 && tokens[8] == 45, "replay preserves the generated token history");
    scheduler.update_from_output(replay, ModelOutput{{{second_id, {}, 46}}});

    const auto next = scheduler.schedule();
    Check(next.batches().size() == 1 && next.batches().front().req_id() == waiting_id,
          "the resumed request still finishes at its original generation limit");
    scheduler.update_from_output(next, ModelOutput{{{waiting_id, {}, std::nullopt}}});
    Check(!scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 4, "all requests finish and return KV");
}

void CheckSchedulerPreemptsCurrentTail() {
    auto blocks = MakeBlockPool(3);
    Scheduler scheduler(blocks, 2);
    Request first({11, 12, 13, 14}, 3);
    Request second({21, 22, 23}, 3);
    const auto first_id = first.req_id();
    const auto second_id = second.req_id();
    scheduler.add_request(std::move(first));
    scheduler.add_request(std::move(second));

    for (std::int32_t step = 0; step < 2; ++step) {
        const auto input = scheduler.schedule();
        Check(input.batches().size() == 2, "both requests fit before the tail needs another block");
        scheduler.update_from_output(input, ModelOutput{{{first_id, {}, 31 + step}, {second_id, {}, 41 + step}}});
    }

    const auto decode = scheduler.schedule();
    Check(decode.batches().size() == 1 && decode.batches().front().req_id() == first_id,
          "the blocked tail preempts itself without removing the request already in the batch");
    scheduler.update_from_output(decode, ModelOutput{{{first_id, {}, 33}}});

    const auto replay = scheduler.schedule();
    Check(replay.batches().size() == 1, "the tail is readmitted for replay");
    const auto& item = replay.batches().front();
    Check(item.req_id() == second_id && item.kv_len() == 4 && item.num_input_tokens() == 1 &&
              *static_cast<const std::int32_t*>(item.input_ids().data_ptr()) == 42,
          "replay reuses a cached block that includes a generated token");
    scheduler.update_from_output(replay, ModelOutput{{{second_id, {}, 43}}});
    Check(!scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 3, "the preempted tail finishes");
}

void CheckSchedulerRejectsDecodeBeyondPoolCapacity() {
    auto blocks = MakeBlockPool(1);
    Scheduler scheduler(blocks);
    Request request({11, 12, 13}, 3);
    const auto id = request.req_id();
    scheduler.add_request(std::move(request));
    scheduler.update_from_output(scheduler.schedule(), ModelOutput{{{id, {}, 14}}});
    scheduler.update_from_output(scheduler.schedule(), ModelOutput{{{id, {}, 15}}});

    try {
        scheduler.schedule();
    } catch (const std::length_error&) {
        return;
    }
    throw std::runtime_error("decode beyond the whole KV pool must fail instead of preempting itself");
}

void CheckSchedulerSubmissionLimit() {
    auto blocks = MakeBlockPool(1); // 4 个 KV 位置。
    Scheduler scheduler(blocks);
    bool rejected = false;
    try {
        scheduler.add_request({1, 2, 3, 4, 5}, 1);
    } catch (const std::length_error&) {
        rejected = true;
    }
    Check(rejected && !scheduler.has_unfinished_requests(), "prompt larger than the pool must not enter the queue");
    const auto id = scheduler.add_request({1, 2, 3, 4}, 3);
    const auto input = scheduler.schedule();
    scheduler.update_from_output(input, ModelOutput{{{id, {}, 5}}});
    Check(!scheduler.has_unfinished_requests() && blocks.num_free_blocks() == 1,
          "a full prompt can still emit its last token and release the block");
}

} // namespace

int main() {
    try {
        CheckBlockBudget();
        CheckBlockAllocation();
        CheckBlockPinAndEviction();
        CheckRequestAllocation();
        CheckRequestPrefixReuse();
        CheckPrefillCapacity();
        CheckSchedulerPrefill();
        CheckSchedulerTokenBudget();
        CheckSchedulerUpdateFromOutput();
        CheckSchedulerCancel();
        CheckSchedulerReservesFirstDecodeSlot();
        CheckSchedulerPreemptsAndReplays();
        CheckSchedulerPreemptsCurrentTail();
        CheckSchedulerRejectsDecodeBeyondPoolCapacity();
        CheckSchedulerSubmissionLimit();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
