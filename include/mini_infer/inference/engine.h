#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/inference/request_result.h"

namespace mtensor {

class Scheduler;
class Worker;

class Engine {
public:
    Engine(const InferenceConfig& inference_config, const ModelConfig& model_config);
    ~Engine();

    // 接收已分词的 prompt：成功返回 Waiting 和请求 ID，拒绝则返回 Error 和原因。
    RequestResult submit(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 在轮次之间取消；请求不在队列时返回 nullopt。
    std::optional<RequestResult> cancel(RequestId req_id);
    bool has_unfinished_requests() const;

    // 返回本轮有进展的请求。即使没有生成 token，也返回抢占、完成或失败的状态。
    std::vector<RequestResult> step();

private:
    WorkerConfig init_worker_config(const ModelConfig& model_config) const;
    SchedulerConfig init_scheduler_config() const;

    InferenceConfig config_;
    CommonModelConfig model_config_;
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<Worker> worker_;
};

// 从整份启动 YAML 创建 Engine；相对的 model_dir 以 YAML 所在目录为基准。
Engine StartEngine(const std::filesystem::path& config_path);

} // namespace mtensor
