#include <cstddef>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mini_infer/nn/modules/module.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/modules/linear.h"

namespace {
using namespace mtensor;

class TestModule final : public Module {
public:
    TestModule(std::string name, float value)
        : Module(std::move(name)) {
        weight_index_ = register_parameter("weight", full({}, value, Dtype::kFloat32));
    }

    using Module::register_module;
    using Module::register_parameter;

    Tensor forward(const Tensor& x) override { return x; }
    const Tensor& weight() const { return parameter(weight_index_); }

private:
    std::size_t weight_index_;
};

void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

float ReadFloat(const Tensor& tensor) {
    Check(tensor.device() == Device::kCPU && tensor.dtype() == Dtype::kFloat32 && tensor.numel() == 1,
          "Expected one CPU float");
    return *static_cast<const float*>(tensor.data_ptr());
}

void CheckInvalidRegistrations() {
    TestModule root("Root", 1.0f);
    auto child = std::make_shared<TestModule>("Leaf", 2.0f);
    root.register_module("child", child);

    const auto expect_invalid = [](auto register_item, const std::string& message) {
        try {
            register_item();
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(message);
    };
    for (const std::string name : {"", "a.b", "weight", "child"}) {
        expect_invalid([&] { root.register_parameter(name, root.weight()); },
                       "Accepted invalid parameter name '" + name + "'");
        expect_invalid([&] { root.register_module(name, child); },
                       "Accepted invalid child name '" + name + "'");
    }
    expect_invalid([&] { root.register_module<TestModule>("unused", nullptr); },
                   "Accepted a null child");
    const auto& children = root.named_children();
    const auto parameters = root.parameters();
    Check(children.size() == 1 && children[0].first == "child" && children[0].second == child &&
              parameters.size() == 2 && parameters[0].data_ptr() == root.weight().data_ptr() &&
              parameters[1].data_ptr() == child->weight().data_ptr(),
          "Rejected registrations must preserve the original child and parameters");
}

void CheckModuleTree() {
    TestModule root("Root", 1.0f);
    const auto left = std::make_shared<TestModule>("Branch", 2.0f);
    const auto leaf = std::make_shared<TestModule>("Leaf", 3.0f);
    const auto right = std::make_shared<TestModule>("Branch", 4.0f);
    root.register_module("left", left);
    left->register_module("leaf", leaf);
    root.register_module("right", right);
    right->register_module("shared_leaf", leaf);

    const auto& children = root.named_children();
    Check(children.size() == 2 && children[0].second == left && children[1].second == right,
          "named_children must contain only direct children in registration order");

    using Visits = std::vector<std::tuple<const Module*, std::string, std::size_t>>;
    Visits visits;
    const auto visit_fn = [&](const Module& module, std::string_view registered_name, std::size_t depth) {
        visits.emplace_back(&module, registered_name, depth);
    };
    std::unordered_set<const Module*> visited;
    root.visit_module_tree(visit_fn, visited);
    Check(visits == Visits{{&root, "", 0}, {left.get(), "left", 1},
                           {leaf.get(), "leaf", 2}, {right.get(), "right", 1}},
          "visit_module_tree must visit each module once at its first depth-first position");

    visits.clear();
    visited.clear();
    left->visit_module_tree(visit_fn, visited, "subtree", 3);
    Check(visits == Visits{{left.get(), "subtree", 3}, {leaf.get(), "leaf", 4}},
          "Traversal from a subtree must use the supplied root name and depth");

    const auto parameters = root.parameters();
    Check(parameters.size() == 4 &&
              parameters[0].data_ptr() == root.weight().data_ptr() &&
              parameters[1].data_ptr() == left->weight().data_ptr() &&
              parameters[2].data_ptr() == leaf->weight().data_ptr() &&
              parameters[3].data_ptr() == right->weight().data_ptr(),
          "parameters must return each module's original tensors before its children's");

    std::ostringstream out;
    root.print(out);
    Check(out.str() == "Root\n  left: Branch\n    leaf: Leaf\n  right: Branch\n",
          "print must show each module once under its first registered path");

    // 转换前取出的参数句柄、登记表和共享子模块仍须指向同一份权重。
    auto weight = parameters[2];
    weight.requires_grad_(true);
    (weight * 2.0f).backward();
    Check(&root.to_(Dtype::kBFloat16) == &root, "to_(dtype) must return the original module");
    for (const auto* module : {&root, left.get(), leaf.get(), right.get()}) {
        Check(module->dtype() == Dtype::kBFloat16 && module->weight().dtype() == Dtype::kBFloat16,
              "Module and parameter dtypes must change throughout the tree");
    }
    Check(weight.shares_storage(leaf->weight()) && weight.shares_storage(root.parameters()[2]) &&
              weight.requires_grad() && !weight.grad_node() && weight.grad().dtype() == Dtype::kBFloat16 &&
              !root.weight().requires_grad(),
          "Conversion must preserve parameter handles, leaf status and gradients");

    const auto* data = weight.data_ptr();
    const auto* grad = weight.grad().data_ptr();
    Check(&root.to_(Device::kCPU).to_(Dtype::kBFloat16) == &root &&
              weight.data_ptr() == data && weight.grad().data_ptr() == grad,
          "An unchanged device and dtype must preserve parameter and gradient storage");
    Check(&root.to_(Device::kCPU, Dtype::kFloat32) == &root &&
              ReadFloat(leaf->weight()) == 3.0f && ReadFloat(weight.grad()) == 2.0f,
          "Combined conversion must preserve parameter and gradient values");
}

void CheckLinearConversion() {
    // 即使物理形状吻合，其他模块的四维参数也不能按 Linear 权重解包。
    TestModule other("Other", 1.0f);
    auto ordinary = full({2, 4, 16, 2}, 1, Dtype::kBFloat16);
    other.register_parameter("kernel", ordinary);
    other.to_(Dtype::kFloat32);
    Check(ordinary.shape() == std::vector<int>{2, 4, 16, 2} && ordinary.dtype() == Dtype::kFloat32,
          "An unrelated 4D parameter must retain its shape");

    Linear layer(1, 1, true, Device::kCPU, Dtype::kBFloat16);
    auto parameters = layer.parameters();
    parameters[0].fill_(2.0f);
    parameters[1].fill_(1.0f);
    const auto old_view = parameters[0].transpose(0, 1);
    const SavedTensor saved(old_view);
    layer.to_(Dtype::kFloat32);
    Check(old_view.dtype() == Dtype::kBFloat16 && !old_view.shares_storage(parameters[0]),
          "Existing views must keep their original storage");
    bool invalidated = false;
    try {
        (void)saved.unpack();
    } catch (const std::logic_error&) {
        invalidated = true;
    }
    Check(invalidated, "A forward snapshot of the old weight must be invalidated");
    auto output = layer(full({1, 1}, 3.0f, Dtype::kFloat32));
    Check(ReadFloat(output) == 7.0f, "Linear forward must use the converted weight and bias");
    output.backward();
    Check(ReadFloat(parameters[0].grad()) == 3.0f && ReadFloat(parameters[1].grad()) == 1.0f,
          "Converted Linear parameters must still receive gradients");
}

}  // namespace

int main() {
    try {
        CheckModuleTree();
        CheckLinearConversion();
        CheckInvalidRegistrations();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
