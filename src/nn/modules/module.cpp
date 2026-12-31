#include <ostream>
#include <stdexcept>
#include <utility>

#include "mini_infer/nn/modules/module.h"
#include "core/tensor/check.h"

namespace mtensor {
namespace {

// 只读遍历和加载、迁移共用 DFS，保留入口的 const 限定。共享模块只访问一次。
template <typename Node, typename Visitor>
void VisitTree(Node& node, const Visitor& visit, std::unordered_set<const Module*>& visited,
               std::string_view name = {}, std::size_t depth = 0) {
    if (!visited.insert(&node).second) return;
    visit(node, name, depth);
    for (const auto& [child_name, child] : node.named_children()) {
        VisitTree<Node>(*child, visit, visited, child_name, depth + 1);
    }
}

} // namespace

Module::Module(std::string name, Dtype dtype)
    : name_(std::move(name)), dtype_(dtype) {}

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
    const auto convert_parameters = [&](Module& module, std::string_view, std::size_t) {
        for (auto& entry : module.parameters_) {
            auto& parameter = entry.tensor;
            module.convert_parameter(parameter, device.value_or(parameter.device()), dtype.value_or(parameter.dtype()));
        }
        if (dtype && &module != this) module.dtype_ = *dtype;
    };
    std::unordered_set<const Module*> visited;
    VisitTree(*this, convert_parameters, visited);
    // 整棵树迁移成功后再更新根模块的精度，和 Model::to_ 更新配置的时机一致。
    if (dtype) dtype_ = *dtype;
    return *this;
}

void Module::check_registration_name(const std::string& name) const {
    if (name.empty() || name.find('.') != std::string::npos) {
        throw std::invalid_argument("Module: registration name must be nonempty and contain no dots");
    }
    for (const auto& parameter : parameters_) {
        if (parameter.name == name) {
            throw std::invalid_argument("Module: name already registered: " + name);
        }
    }
    for (const auto& child : children_) {
        if (child.first == name) {
            throw std::invalid_argument("Module: name already registered: " + name);
        }
    }
}

std::size_t Module::register_parameter(std::string name, Tensor tensor) {
    check_registration_name(name);
    parameters_.push_back({std::move(name), std::move(tensor)});
    return parameters_.size() - 1;
}

void Module::register_child(std::string name, std::shared_ptr<Module> child) {
    check_registration_name(name);
    if (!child) throw std::invalid_argument("Module: child module must not be null");
    children_.emplace_back(std::move(name), std::move(child));
}

void Module::visit_module_tree(const ModuleVisitor& visit_fn, std::unordered_set<const Module*>& visited,
                               std::string_view registered_name, std::size_t depth) const {
    VisitTree(*this, visit_fn, visited, registered_name, depth);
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
            result.push_back(parameter.tensor);
        }
    }, visited);
    return result;
}

void Module::visit_named_modules(
    const std::function<void(const Module&, std::string_view module_path, std::size_t depth)>& visit) const {
    std::string module_path;
    std::vector<std::size_t> lengths;
    const auto visit_path = [&](const Module& module, std::string_view registered_name, std::size_t depth) {
        // 回到同层的兄弟节点时，保留它们共同的父路径。
        lengths.resize(depth);
        module_path.resize(depth == 0 ? 0 : lengths.back());
        if (!module_path.empty()) module_path += '.';
        module_path += registered_name;
        lengths.push_back(module_path.size());
        visit(module, module_path, depth);
    };
    std::unordered_set<const Module*> visited;
    visit_module_tree(visit_path, visited);
}

void Module::visit_named_parameters(
    const std::function<void(const std::string&, const Tensor&, const Module&)>& visit) const {
    visit_named_modules([&](const Module& module, std::string_view module_path, std::size_t) {
        for (const auto& entry : module.parameters_) {
            visit(entry.full_name(module_path), entry.tensor, module);
        }
    });
}

std::vector<std::pair<std::string, Tensor>> Module::named_parameters() const {
    std::vector<std::pair<std::string, Tensor>> result;
    visit_named_parameters([&](const std::string& name, const Tensor& parameter, const Module&) {
        result.emplace_back(name, parameter);
    });
    return result;
}

}  // namespace mtensor
