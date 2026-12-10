#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cuda_runtime.h>

#include "mini_infer/ops/sample.h"
#include "backend/dispatch.h"
#include "core/runtime/cuda_check.h"
#include "core/runtime/device_context.h"

namespace mtensor {
namespace {

constexpr int kThreads = 256;

__global__ void GreedySampleKernel(const float* logits, const std::int32_t* sample_rows, int vocab_size, std::size_t row_stride,
                                   std::size_t token_stride, std::int32_t* token_ids) {
    using Candidate = cub::KeyValuePair<int, float>;
    using Reduction = cub::BlockReduce<Candidate, kThreads>;
    __shared__ Reduction::TempStorage storage;

    const auto* row_scores = logits + sample_rows[blockIdx.x] * row_stride;
    Candidate best(0, row_scores[0]);
    for (std::size_t token = threadIdx.x; token < static_cast<std::size_t>(vocab_size); token += blockDim.x) {
        const float score = row_scores[token * token_stride];
        if (score > best.value) best = Candidate(static_cast<int>(token), score);
    }
    const auto winner = Reduction(storage).Reduce(best, cub::ArgMax{});
    if (threadIdx.x == 0) token_ids[blockIdx.x] = winner.key;
}

} // namespace

void GreedySampleCUDA(DeviceContext& context, const Tensor& logits, const Tensor& rows, Tensor& token_ids) {
    GreedySampleKernel<<<rows.size(0), kThreads, 0, context.cuda_stream()>>>(
        static_cast<const float*>(logits.data_ptr()), static_cast<const std::int32_t*>(rows.data_ptr()),
        logits.size(1), logits.stride()[0], logits.stride()[1], static_cast<std::int32_t*>(token_ids.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mtensor
