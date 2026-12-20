#include <utility>
#include <variant>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

Model::Model(std::string name, ModelConfig config)
    : Module(std::move(name), {}, std::visit([](const auto& value) { return value.dtype; }, config)),
      config_(std::move(config)) {}

Model& Model::to_(Dtype dtype) {
    Module::to_(dtype);
    std::visit([dtype](auto& config) { config.dtype = dtype; }, config_);
    return *this;
}

Model& Model::to_(Device device, Dtype dtype) {
    Module::to_(device, dtype);
    std::visit([dtype](auto& config) { config.dtype = dtype; }, config_);
    return *this;
}

} // namespace mtensor
