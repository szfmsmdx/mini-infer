#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace mtensor {
class ModelInput;

namespace profile {

// 枚举值既是掩码的位号，也是 profiler.cpp 中 names 的下标。新增标签时两处顺序要一致。
// 各组连续排列：system [Measure, Forward)、model [Forward, Add)、operator [Add, Count)。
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
    // phase 是 system 末尾的子集 [Prefill, Forward)。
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
    SwiGLU,
    GateUpSwiGLU,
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
// Scope 只合并全局掩码与当前线程的 visible，不直接查询阶段和层号。
extern std::uint64_t enabled;
struct Selection {
    std::uint64_t visible = 0;  // 当前上下文额外开放的 model 和 operator 标签。
    std::uint64_t in_layer = 0; // 已通过阶段筛选，进入选中层后可用的标签。
    unsigned label_row = 0;     // 预注册名称表的行号，0 表示不补阶段或层号。
};
inline thread_local Selection current;
void Push(Tag tag, int layer = -1);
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
    explicit Scope(Tag tag)
        : active_(((detail::enabled | detail::current.visible) & detail::Bit(tag)) != 0) {
        if (active_) detail::Push(tag);
    }
    ~Scope() { finish(); }
    void finish() {
        if (active_) {
            detail::Pop();
            active_ = false;
        }
    }
#else
    explicit Scope(Tag) {}
    void finish() {}
#endif
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
#ifdef ENABLE_PROFILING
    bool active_;
#endif
};

// Worker 按批次设置阶段，Decoder 层在其内设置层号。即使父区间不显示，筛选条件仍生效。
// 退出层时恢复批次的掩码和名称行，退出批次时再恢复调用方的上下文。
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
