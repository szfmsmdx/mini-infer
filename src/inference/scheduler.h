#pragma once

namespace mtensor {

class CacheManager;
struct StepPlan;

class Scheduler {
public:
    explicit Scheduler(CacheManager& cache_manager);

    // 为本轮选定请求和输入 token；不执行前向，也不推进请求的计算进度。
    StepPlan schedule();

private:
    CacheManager& cache_manager_;
};

} // namespace mtensor
