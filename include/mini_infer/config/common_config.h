#pragma once

namespace mtensor {

struct CommonConfig {
    virtual ~CommonConfig() = default;
    virtual void validate() const = 0;
};

} // namespace mtensor
