#pragma once

#include <chrono>
#include <functional>
#include <type_traits>
#include <utility>

namespace mtensor {

// 测量一次同步调用的耗时。void 调用返回毫秒数，有返回值时一并按值返回结果。
template <typename Func, typename... Args>
auto TimeMs(Func&& func, Args&&... args) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    if constexpr (std::is_void_v<std::invoke_result_t<Func, Args...>>) {
        std::invoke(std::forward<Func>(func), std::forward<Args>(args)...);
        return elapsed();
    } else {
        auto result = std::invoke(std::forward<Func>(func), std::forward<Args>(args)...);
        return std::pair{std::move(result), elapsed()};
    }
}

} // namespace mtensor
