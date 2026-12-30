#pragma once

#include <algorithm>
#include <cstddef>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

namespace mtensor::cpu {

// 按调用线程的 OpenMP 配置请求整组线程。任务少时串行，不随每层的行数或列块数反复缩放线程组。
inline int ParallelThreads() {
#if defined(_OPENMP) && __has_include(<omp.h>)
    if (omp_in_parallel()) return 1;
#if _OPENMP >= 200805
    return std::min(omp_get_max_threads(), omp_get_thread_limit());
#else
    return omp_get_max_threads();
#endif
#else
    return 1;
#endif
}

// 进入并行区的最低工作量，分别按元素和乘加次数估算。
constexpr std::size_t kMinParallelElements = 8192;
constexpr std::size_t kMinParallelMultiplyAdds = 32768;

inline int ParallelThreads(std::size_t work, std::size_t min_work) {
    return work >= min_work ? ParallelThreads() : 1;
}

inline int ParallelRowThreads(std::size_t rows, std::size_t elements) {
    if (rows < 2) return 1;
    const int threads = ParallelThreads(elements, kMinParallelElements);
    if (rows >= static_cast<std::size_t>(threads)) return threads;

    // 整行不能拆分，按能参与计算的线程比例提高并行门槛，少量长行仍可并行。
    const auto min_elements = kMinParallelElements * threads / rows;
    return elements >= min_elements ? threads : 1;
}

} // namespace mtensor::cpu
