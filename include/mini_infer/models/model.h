#pragma once

#include <memory>

#include "mini_infer/config/model_config.h"
#include "mini_infer/modules/module.h"

namespace mtensor {

class Model : public Module {
public:
    virtual ModelConfig config() const = 0;

protected:
    using Module::Module;
};

std::unique_ptr<Model> CreateModel(const ModelConfig& config, Device device);

} // namespace mtensor
