#include <utility>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

Model::Model(std::string name, std::unique_ptr<ModelConfig> config)
    : Module(std::move(name), {}, config->dtype), config_(std::move(config)) {
    config_->validate();
}

Model& Model::to_(Dtype dtype) {
    Module::to_(dtype);
    config_->dtype = dtype;
    return *this;
}

Model& Model::to_(Device device, Dtype dtype) {
    Module::to_(device, dtype);
    config_->dtype = dtype;
    return *this;
}

} // namespace mtensor
