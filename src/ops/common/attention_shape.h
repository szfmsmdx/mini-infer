#pragma once

#include <stdexcept>

namespace mtensor {

inline int HeadWidth(int channels, int heads,
                     const char* message = "channels and heads must be positive, and channels must be divisible by heads") {
    if (channels <= 0 || heads <= 0 || channels % heads != 0) {
        throw std::invalid_argument(message);
    }
    return channels / heads;
}

}  // namespace mtensor
