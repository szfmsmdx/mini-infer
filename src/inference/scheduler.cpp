#include "inference/scheduler.h"

namespace mtensor {

Scheduler::Scheduler(CacheManager& cache_manager)
    : cache_manager_(cache_manager) {}

} // namespace mtensor
