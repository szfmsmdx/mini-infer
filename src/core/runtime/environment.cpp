#include <cstdint>
#include <memory>
#include <stdexcept>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "mini_infer/core/runtime/environment.h"
#include "core/runtime/cpu_affinity.h"
#include "core/runtime/device_context.h"

namespace mtensor {
namespace {

thread_local const ScopedEnvironment* current_environment = nullptr;

} // namespace

void RuntimeConfig::validate(Device device) const {
    if (!num_threads) return;
    if (*num_threads < 1) throw std::invalid_argument("num_threads must be positive");
    if (device != Device::kCPU) return;
#if !defined(_OPENMP) || !__has_include(<omp.h>)
    if (*num_threads > 1) throw std::invalid_argument("num_threads > 1 requires an OpenMP build");
#elif _OPENMP >= 200805
    if (*num_threads > omp_get_thread_limit()) throw std::invalid_argument("num_threads exceeds the OpenMP thread limit");
#endif
}

ScopedEnvironment::ScopedEnvironment(Device device, const RuntimeConfig& config)
    : device_(device), config_(config), previous_env_(current_environment) {
    config.validate(device);
    GetDeviceContext(device);
#if defined(_OPENMP) && __has_include(<omp.h>)
    const bool reuse_cpu_affinity = previous_env_ && previous_env_->device_ == Device::kCPU &&
                                    previous_env_->config_.num_threads == config.num_threads;
    if (device == Device::kCPU && !reuse_cpu_affinity) {
        cpu_affinity_ = std::make_unique<ScopedCpuAffinity>(config.num_threads);
    }
#endif
    current_environment = this;
}

ScopedEnvironment::~ScopedEnvironment() {
    current_environment = previous_env_;
}

std::uint32_t ScopedEnvironment::default_seed() noexcept {
    return current_environment ? current_environment->config_.seed : RuntimeConfig{}.seed;
}

bool ScopedEnvironment::is_active(Device device) noexcept {
    return current_environment && current_environment->device_ == device;
}

} // namespace mtensor
