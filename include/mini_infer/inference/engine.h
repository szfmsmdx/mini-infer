#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/inference/request_result.h"

namespace mtensor {

class Scheduler;
class Worker;
namespace profile {
class Metrics;
}

class Engine {
public:
    // 可选的服务端计数器由调用方持有，生命周期须覆盖 Engine。
    Engine(const InferenceConfig& inference_config, const ModelConfig& model_config, profile::Metrics* metrics = nullptr);
    ~Engine();

    // 接收已分词的 prompt：成功返回 Waiting 和请求 ID，拒绝则返回 Error 和原因。
    RequestResult submit(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 在轮次之间取消；请求不在队列时返回 nullopt。
    std::optional<RequestResult> cancel(RequestId req_id);
    // 只返回实际取消的请求，每个 ID 至多一次。按 req_id 匹配结果，不依赖输入顺序。
    std::vector<RequestResult> cancel(const std::vector<RequestId>& req_ids);
    bool has_unfinished_requests() const;

    // 在当前线程运行到所有请求结束，按提交顺序返回每条请求的终态和本次 run 生成的 token。
    // 调用前已由 step() 返回的 token 不会重复返回。
    std::vector<GenerationResult> run();

    // 自行驱动 step() 时，在执行线程的循环外持有此对象，应用 Engine 的运行配置。
    [[nodiscard]] ScopedEnvironment execution_scope() const;

    // 沿用当前线程的环境。即使没有生成 token，也返回抢占、完成或失败的状态。
    // 请求错误通过 kError 返回。推理中的未处理异常会终止进程。
    std::vector<RequestResult> step() noexcept;

private:
    ScopedEnvironment initialize_runtime(const InferenceConfig& inference_config, const ModelConfig& model_config);

    Device device_;
    RuntimeConfig runtime_config_;
    std::size_t max_seq_len_;
    int vocab_size_;
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<Worker> worker_;
};

// 从整份启动 YAML 创建 Engine；相对的 model_dir 以 YAML 所在目录为基准。
Engine StartEngine(const std::filesystem::path& config_path);

} // namespace mtensor
