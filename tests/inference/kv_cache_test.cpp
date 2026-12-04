#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

#include "inference/block_manager.h"
#include "inference/cache_manager.h"
#include "inference/request.h"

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

} // namespace

int main() {
    try {
        CheckBlockAllocation();
        CheckBlockPinAndEviction();
        CheckRequestAllocation();
        CheckRequestPrefixReuse();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
