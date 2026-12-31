#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mini_infer/core/runtime/environment.h"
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

    // 构造时只分配并注册参数。首次使用前加载权重、显式初始化或自行写入。
    // 空路径表示当前模块。子模块未单独指定时，沿用父模块的初始化方式。
    //
    // std::mt19937 rng(42);
    // WeightInitFn init_q = weight_init::make_normal_initializer(rng, 0.02f);
    // layer.initialize_weights({
    //     {"", WeightInitKind::kNormal},
    //     {"self_attn", WeightInitKind::kKaimingUniform},
    //     {"self_attn.q_proj", init_q},
    // });
    //
    // 未匹配或指定 kNone 的参数保持原值。
    // 按 named_parameters() 的登记顺序写入，匹配的 bias 清零。seed 只控制内置分布。
    // Kaiming 仅用于二维权重。归一化层可单独指定 kOnes。
    void initialize_weights(const std::vector<ModuleWeightInit>& initializers,
                            std::uint32_t seed = ScopedEnvironment::default_seed());

protected:
    explicit Module(std::string name = "Module", Dtype dtype = Dtype::kFloat32);

    // 登记顺序固定。子模块保留索引，避免参数表扩容或加载时变更布局后持有旧句柄。
    std::size_t register_parameter(std::string name, Tensor tensor);
    const Tensor& parameter(std::size_t index) const { return parameters_.at(index).tensor; }

    // 按登记顺序访问参数全名、登记的句柄和直接注册它的模块。共享模块只访问一次。
    void visit_named_parameters(
        const std::function<void(const std::string&, const Tensor&, const Module&)>& visit) const;

    // 可以共享子模块，调用方须保证登记关系无环。
    template <typename T>
    std::shared_ptr<T> register_module(std::string name, std::shared_ptr<T> child) {
        register_child(std::move(name), child);
        return child;
    }

private:
    // 只有使用专用布局的层需要在迁移前还原参数。
    virtual void convert_parameter(Tensor& parameter, Device device, Dtype dtype) const {
        parameter.to_(device, dtype);
    }

    // 与 visit_module_tree 的局部注册名不同，这里传入相对当前模块的完整路径。
    void visit_named_modules(
        const std::function<void(const Module&, std::string_view module_path, std::size_t depth)>& visit) const;
    Module& convert(std::optional<Device> device, std::optional<Dtype> dtype);
    void register_child(std::string name, std::shared_ptr<Module> child);
    void check_registration_name(const std::string& name) const;

    std::string name_;
    Dtype dtype_;
    struct Parameter {
        std::string name;
        Tensor tensor;

        std::string full_name(std::string_view module_path) const {
            return module_path.empty() ? name : std::string(module_path) + "." + name;
        }
    };
    std::vector<Parameter> parameters_;
    std::vector<NamedChild> children_;
};

}  // namespace mtensor
