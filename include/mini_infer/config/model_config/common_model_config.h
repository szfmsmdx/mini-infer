#pragma once

#include <string_view>

#include "mini_infer/config/common_config.h"

namespace mtensor {

struct CommonModelConfig : CommonConfig {
    CommonModelConfig(int vocab_size = 0, int context_length = 0, int channels = 0, int heads = 0, int layers = 0);

    std::string_view model_type;
    int vocab_size;
    int context_length;
    int channels;
    int heads;
    int layers;
    int num_key_value_heads = 0;
    int head_dim = 0;

    void validate() const override;
};

} // namespace mtensor
