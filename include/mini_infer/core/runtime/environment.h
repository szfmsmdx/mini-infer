#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "mini_infer/core/tensor/device.h"

namespace mtensor {

struct RuntimeConfig {
    std::uint32_t seed = 1337;
    std::optional<int> num_threads; // 仅用于 CPU。不指定时沿用 OpenMP 设置和自动选核策略。

    void validate(Device device) const;
};

class ScopedCpuAffinity;

// 在当前线程应用运行配置。按构造的逆序在同一线程退出，恢复调用方的设置。
class ScopedEnvironment {
public:
    ScopedEnvironment(Device device, const RuntimeConfig& config);
    ~ScopedEnvironment();
    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

    // 只提供默认种子，各模块仍独立持有随机数生成器。
    static std::uint32_t default_seed() noexcept;
    // 加载权重时判断当前线程是否已进入该设备的运行环境。
    static bool is_active(Device device) noexcept;

private:
    Device device_;
    RuntimeConfig config_;
    std::unique_ptr<ScopedCpuAffinity> cpu_affinity_;
    const ScopedEnvironment* previous_env_;
};

} // namespace mtensor
