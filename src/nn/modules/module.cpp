#include <ostream>
#include <random>
#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/module.h"
#include "core/tensor/check.h"

namespace mtensor {

Module::Module(std::string name, std::string_view initializer_name, Dtype dtype)
    : name_(std::move(name)), dtype_(dtype) {
    if (initializer_name.empty()) return;
    if (initializer_name == "normal")
        init_kind_ = Init::kNormal;
    else if (initializer_name == "uniform")
        init_kind_ = Init::kUniform;
    else if (initializer_name == "kaiming_normal")
        init_kind_ = Init::kKaimingNormal;
    else if (initializer_name == "kaiming_uniform")
        init_kind_ = Init::kKaimingUniform;
    else
        throw std::invalid_argument(name_ + ": unknown weight initializer: " + std::string(initializer_name));
}

void Module::initialize_named_weight(Tensor& values, int fan_in, int fan_out) const {
    if (!has_named_initializer()) throw std::logic_error(name_ + ": no named initializer selected");
    thread_local std::mt19937 rng(std::random_device{}());
    const auto count = values.numel();
    if (init_kind_ == Init::kNormal) {
        weight_init::normal_(values.data_ptr(), values.dtype(), count, rng);
    } else if (init_kind_ == Init::kUniform) {
        weight_init::uniform_(values.data_ptr(), values.dtype(), count, rng);
    } else {
        if (fan_in <= 0 || fan_out <= 0 || count / fan_in != static_cast<std::size_t>(fan_out) ||
            count % fan_in != 0) {
            throw std::invalid_argument(name_ + ": Kaiming initialization requires a two-dimensional weight");
        }
        if (init_kind_ == Init::kKaimingNormal)
            weight_init::kaiming_normal_(values.data_ptr(), values.dtype(), rng, fan_in, fan_out);
        else
            weight_init::kaiming_uniform_(values.data_ptr(), values.dtype(), rng, fan_in, fan_out);
    }
}

Tensor Module::forward(const Tensor&) {
    throw std::logic_error(name_ + " does not support forward with a single Tensor");
}

Module& Module::to_(Device device) {
    return convert(device, std::nullopt);
}

Module& Module::to_(Dtype dtype) {
    return convert(std::nullopt, dtype);
}

Module& Module::to_(Device device, Dtype dtype) {
    return convert(device, dtype);
}

Module& Module::convert(std::optional<Device> device, std::optional<Dtype> dtype) {
    if (dtype) CheckFloatingDtype(*dtype, "Module::to_ requires a floating-point dtype");
    std::unordered_set<const Module*> visited;
    visit_module_tree([&](const Module& node, std::string_view, std::size_t) {
        // DFS 提供只读引用。to_ 的起点和登记的子模块均可写。
        auto& module = const_cast<Module&>(node);
        for (auto& entry : module.parameters_) {
            auto& parameter = entry.second;
            parameter.to_(device.value_or(parameter.device()), dtype.value_or(parameter.dtype()));
        }
        if (dtype && &module != this) module.dtype_ = *dtype;
    },
                      visited);
    // 整棵树迁移成功后再更新根模块的精度，和 Model::to_ 更新配置的时机一致。
    if (dtype) dtype_ = *dtype;
    return *this;
}

void Module::check_registration_name(const std::string& name) const {
    if (name.empty() || name.find('.') != std::string::npos) {
        throw std::invalid_argument("Module: registration name must be nonempty and contain no dots");
    }
    for (const auto& parameter : parameters_) {
        if (parameter.first == name) {
            throw std::invalid_argument("Module: name already registered: " + name);
        }
    }
    for (const auto& child : children_) {
        if (child.first == name) {
            throw std::invalid_argument("Module: name already registered: " + name);
        }
    }
}

void Module::register_parameter(std::string name, const Tensor& parameter) {
    check_registration_name(name);
    parameters_.emplace_back(std::move(name), parameter);
}

void Module::register_child(std::string name, std::shared_ptr<Module> child) {
    check_registration_name(name);
    if (!child) throw std::invalid_argument("Module: child module must not be null");
    children_.emplace_back(std::move(name), std::move(child));
}

void Module::visit_module_tree(const ModuleVisitor& visit_fn, std::unordered_set<const Module*>& visited,
                               std::string_view registered_name, std::size_t depth) const {
    if (!visited.insert(this).second) return;
    visit_fn(*this, registered_name, depth);
    for (const auto& [child_name, child] : children_) {
        child->visit_module_tree(visit_fn, visited, child_name, depth + 1);
    }
}

void Module::print(std::ostream& out) const {
    std::unordered_set<const Module*> visited;
    visit_module_tree([&out](const Module& module, std::string_view registered_name, std::size_t depth) {
        out << std::string(depth * 2, ' ');
        if (!registered_name.empty()) out << registered_name << ": ";
        out << module.name() << '\n';
    }, visited);
}

std::vector<Tensor> Module::parameters() const {
    std::vector<Tensor> result;
    std::unordered_set<const Module*> visited;
    visit_module_tree([&result](const Module& module, std::string_view, std::size_t) {
        for (const auto& parameter : module.parameters_) {
            result.push_back(parameter.second);
        }
    }, visited);
    return result;
}

std::vector<std::pair<std::string, Tensor>> Module::named_parameters() const {
    std::vector<std::pair<std::string, Tensor>> result;
    std::vector<std::string> prefixes;
    std::unordered_set<const Module*> visited;
    visit_module_tree([&](const Module& module, std::string_view name, std::size_t depth) {
        // 回到同层的兄弟节点时，保留它们共同的父路径。
        prefixes.resize(depth);
        std::string prefix = depth == 0 ? "" : prefixes.back() + std::string(name) + ".";
        prefixes.push_back(prefix);
        for (const auto& [local_name, parameter] : module.parameters_) {
            result.emplace_back(prefix + local_name, parameter);
        }
    },
                      visited);
    return result;
}

}  // namespace mtensor
