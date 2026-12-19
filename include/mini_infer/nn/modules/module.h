#pragma once

#include <cstddef>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/nn/modules/weight_init.h"

namespace mtensor {

class Module {
public:
    using NamedChild = std::pair<std::string, std::shared_ptr<Module>>;
    using ModuleVisitor = std::function<void(const Module&, std::string_view registered_name, std::size_t depth)>;

    virtual ~Module() = default;
    virtual Tensor forward(const Tensor& x);

    Tensor operator()(const Tensor& x) { return forward(x); }
    const std::string& name() const noexcept { return name_; }
    Dtype dtype() const noexcept { return dtype_; }

    // 创建优化器前逐个迁移参数和已有梯度。中途失败时，已迁移的参数保留新状态。
    Module& to_(Device device);
    virtual Module& to_(Dtype dtype);
    virtual Module& to_(Device device, Dtype dtype);

    // 只返回直接子模块，不包含参数。
    const std::vector<NamedChild>& named_children() const noexcept { return children_; }

    // 每次遍历传入空集合；按登记顺序深度优先访问每个模块一次。
    void visit_module_tree(const ModuleVisitor& visit_fn, std::unordered_set<const Module*>& visited,
                           std::string_view registered_name = {}, std::size_t depth = 0) const;
    void print(std::ostream& out) const;

    // 按登记顺序递归收集；返回的句柄与原参数共享数据和梯度。
    std::vector<Tensor> parameters() const;
    std::vector<std::pair<std::string, Tensor>> named_parameters() const;

protected:
    // 空名沿用层默认值；可选 normal、uniform、kaiming_normal、kaiming_uniform。
    explicit Module(std::string name = "Module", std::string_view initializer_name = {},
                    Dtype dtype = Dtype::kFloat32);
    bool has_named_initializer() const noexcept { return init_kind_ != Init::kDefault; }
    // 已指定名称时调用；Kaiming 需要二维权重 [fan_out, fan_in]。
    void initialize_named_weight(Tensor& values, int fan_in = 0, int fan_out = 0) const;

    // 由派生类的构造函数调用；不需要初始化参数的层可以沿用空实现。
    virtual void init() {}

    void register_parameter(std::string name, const Tensor& parameter);

    // 可以共享子模块，调用方须保证登记关系无环。
    template <typename T>
    std::shared_ptr<T> register_module(std::string name, std::shared_ptr<T> child) {
        register_child(std::move(name), child);
        return child;
    }

private:
    Module& convert(std::optional<Device> device, std::optional<Dtype> dtype);
    void register_child(std::string name, std::shared_ptr<Module> child);
    void check_registration_name(const std::string& name) const;

    std::string name_;
    Dtype dtype_;
    enum class Init { kDefault,
                      kNormal,
                      kUniform,
                      kKaimingNormal,
                      kKaimingUniform };
    Init init_kind_ = Init::kDefault;
    std::vector<std::pair<std::string, Tensor>> parameters_;
    std::vector<NamedChild> children_;
};

}  // namespace mtensor
