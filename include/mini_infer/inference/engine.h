#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "mini_infer/config/inference_config/inference_config.h"

namespace mtensor {

class BlockManager;
class Scheduler;
class Worker;

struct GeneratedToken {
    std::size_t req_id;
    std::int32_t token_id;
};

class Engine {
public:
    // Worker 从 model_path 加载模型到 config.device。
    Engine(const std::filesystem::path& model_path, const InferenceConfig& config);
    ~Engine();

    // 提交已分词的 prompt，生成长度受上下文和 KV 容量限制。返回跨轮使用的请求 ID。
    std::size_t submit(std::vector<std::int32_t> prompt, std::size_t max_new_token);
    // 在两次 step 之间或首次 step 前调用；请求已结束或不存在时无操作。
    void cancel(std::size_t req_id);
    bool has_unfinished_requests() const;

    // 执行并提交一轮，只返回本轮实际生成的 token 及其请求 ID。
    std::vector<GeneratedToken> step();

private:
    InferenceConfig config_;
    std::unique_ptr<BlockManager> blocks_; // 先于 Scheduler 创建，后于 Worker 和 Scheduler 销毁。
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<Worker> worker_;
};

// 从整份启动 YAML 创建 Engine；相对的 model_dir 以 YAML 所在目录为基准。
Engine StartEngine(const std::filesystem::path& config_path);

} // namespace mtensor
