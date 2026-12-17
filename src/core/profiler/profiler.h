#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace mtensor {
class ModelInput;

namespace profile {

// 内部标签与 YAML 名称一一对应。每个执行点只使用编译期常量。
enum class Tag : unsigned {
    Measure,
    Warmup,
    KVProbe,
    Tokenize,
    Enqueue,
    WaitRequests,
    Dispatch,
    WaitResponse,
    SendResponse,
    Step,
    Schedule,
    Execute,
    Update,
    Sample,
    Prefill,
    Decode,
    Mixed,
    Forward,
    Layer,
    Attention,
    MLP,
    LMHead,
    Linear,
    RMSNorm,
    Embedding,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Sqrt,
    Rsqrt,
    Exp,
    Log,
    Sigmoid,
    Silu,
    Softmax,
    Matmul,
    RmsNormOp,
    EmbeddingOp,
    Rope,
    PackedRope,
    CausalAttention,
    PagedCausalAttention,
    GreedySample,
    Sum,
    Mean,
    Min,
    Max,
    CrossEntropy,
    Cast,
    Count
};

#ifdef ENABLE_PROFILING
// 在工具入口、创建任何工作线程之前初始化。普通启动不读 profile YAML。
bool Initialize();
void RegisterLayers(int count);

namespace detail {
constexpr std::uint64_t Bit(Tag tag) {
    return std::uint64_t{1} << static_cast<unsigned>(tag);
}
extern std::uint64_t enabled;
struct Selection {
    std::uint64_t visible = 0;
    std::uint64_t in_layer = 0;
    unsigned label_row = 0;
};
inline thread_local Selection current;
void Push(Tag tag, int layer);
void Pop();
} // namespace detail
#else
inline bool Initialize() {
    if (std::getenv("MINI_INFER_PROFILE")) throw std::runtime_error("Rebuild with -DENABLE_PROFILING=ON");
    return false;
}
inline void RegisterLayers(int) {}
#endif

class Scope {
public:
#ifdef ENABLE_PROFILING
    explicit Scope(Tag tag, int layer = -1)
        : active_(((detail::enabled | detail::current.visible) & detail::Bit(tag)) != 0) {
        if (active_) detail::Push(tag, layer);
    }
    ~Scope() { finish(); }
    void finish() {
        if (active_) {
            detail::Pop();
            active_ = false;
        }
    }
#else
    explicit Scope(Tag, int = -1) {}
    void finish() {}
#endif
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
#ifdef ENABLE_PROFILING
    bool active_;
#endif
};

// 阶段、层号只是过滤条件，关闭上层标签不影响下层。析构时恢复调用方上下文。
class Context {
public:
#ifdef ENABLE_PROFILING
    explicit Context(const ModelInput& input);
    explicit Context(int layer);
    ~Context();
#else
    explicit Context(const ModelInput&) {}
    explicit Context(int) {}
#endif
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

private:
#ifdef ENABLE_PROFILING
    detail::Selection previous_ = detail::current;
    bool pushed_ = false;
#endif
};

} // namespace profile
} // namespace mtensor
