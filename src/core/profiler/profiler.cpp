#include <algorithm>
#include <array>
#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>
#if defined(_WIN32) && !defined(NOMINMAX)
// NVTX 间接包含 windows.h，避免 min/max 宏覆盖 Tensor 的同名方法。
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>

#include "core/profiler/profiler.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/inference/model_input.h"

namespace mtensor::profile {
namespace {

using detail::Bit;
constexpr const char* names[] = {
    "measure", "warmup", "kv_probe",
    "tokenize", "enqueue", "wait_requests", "dispatch", "wait_response", "send_response",
    "step", "schedule", "execute", "update", "sample", "prefill", "decode", "mixed",
    "forward", "layer", "attention", "mlp", "lm_head", "linear", "rms_norm_layer", "embedding_layer",
    "add", "sub", "mul", "div", "neg", "sqrt", "rsqrt", "exp", "log", "sigmoid", "silu", "softmax",
    "matmul", "rmsnorm", "embedding", "rope", "packed_rope", "causal_attention", "paged_causal_attention",
    "greedy_sample", "sum", "mean", "min", "max", "cross_entropy", "cast", "swiglu", "gate_up_swiglu"};
static_assert(std::size(names) == static_cast<unsigned>(Tag::Count) && std::size(names) < 64);

// Initialize 解析筛选条件，RegisterLayers 得到模型深度后才把层号列表转为按层索引的位图。
struct Filters {
    std::uint64_t phases = 0;
    std::uint64_t conditional = 0; // 需要按阶段或层号筛选的 model 和 operator 标签。
    bool restrict_layers = false;  // all 不限层号，空列表则不选任何层。
    std::vector<int> requested_layers;
    std::vector<bool> selected_layers;
};

struct LabelTable {
    nvtxDomainHandle_t domain{};
    std::vector<std::array<nvtxStringHandle_t, std::size(names)>> rows;
    std::array<unsigned, std::size(names)> phase_rows{};
    std::vector<nvtxStringHandle_t> layers;
    nvtxStringHandle_t prefill_tokens{}, decode_tokens{};
};

Filters filters;
LabelTable labels;

std::uint64_t Select(const YAML::Node& config, const char* key, Tag first, Tag end) {
    const auto selection = GetNode(config, key);
    // 标签组连续，两个边界位相减正好覆盖 [first, end)。
    if (selection.IsScalar() && selection.Scalar() == "all") return Bit(end) - Bit(first);
    if (!selection.IsSequence()) throw std::invalid_argument(std::string(key) + " expects all or a list");
    const auto begin = names + static_cast<unsigned>(first);
    const auto limit = names + static_cast<unsigned>(end);
    std::uint64_t mask = 0;
    for (const auto& item : selection) {
        const auto name = item.as<std::string>();
        const auto it = std::find(begin, limit, name);
        if (it == limit) throw std::invalid_argument(std::string("Unknown ") + key + " tag: " + name);
        mask |= std::uint64_t{1} << (it - names);
    }
    return mask;
}

void MarkTokens(nvtxStringHandle_t name, std::size_t count) {
    nvtxEventAttributes_t attr{};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    attr.message.registered = name;
    attr.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    attr.payload.ullValue = count;
    nvtxDomainMarkEx(labels.domain, &attr);
}

} // namespace

std::uint64_t detail::enabled = 0;

bool Initialize() {
    const char* path = std::getenv("MINI_INFER_PROFILE");
    if (!path) return false;
    const auto options = ReadYamlConfig(std::filesystem::u8path(path));
    const auto config = GetNode(options, "instrumentation");
    const auto system = Select(config, "system", Tag::Measure, Tag::Forward);
    const auto compute = Select(config, "model", Tag::Forward, Tag::Add) |
                         Select(config, "operator", Tag::Add, Tag::Count);
    filters.phases = Select(config, "phase", Tag::Prefill, Tag::Forward);
    const auto indices = GetNode(config, "layers");
    filters.restrict_layers = !indices.IsScalar() || indices.Scalar() != "all";
    if (filters.restrict_layers) {
        if (!indices.IsSequence()) throw std::invalid_argument("layers expects all or a list of layer indices");
        filters.requested_layers = indices.as<std::vector<int>>();
        if (std::any_of(filters.requested_layers.begin(), filters.requested_layers.end(), [](int i) { return i < 0; })) {
            throw std::invalid_argument("Layer indices must be nonnegative");
        }
    }

    // 不限阶段和层号的标签走全局常量掩码；其余只在对应执行上下文中开放。
    detail::enabled = system;
    const char* tool = std::getenv("MINI_INFER_PROFILE_TOOL");
    if (tool && std::string_view(tool) == "ncu") detail::enabled |= Bit(Tag::Measure);
    if (filters.restrict_layers || filters.phases != Bit(Tag::Forward) - Bit(Tag::Prefill))
        filters.conditional = compute;
    else
        detail::enabled |= compute;

    labels.domain = nvtxDomainCreateA("mini_infer");
    labels.rows.resize(1);
    for (std::size_t i = 0; i < std::size(names); ++i) {
        labels.rows[0][i] = nvtxDomainRegisterStringA(labels.domain, names[i]);
    }
    labels.prefill_tokens = nvtxDomainRegisterStringA(labels.domain, "prefill_tokens");
    labels.decode_tokens = nvtxDomainRegisterStringA(labels.domain, "decode_tokens");
    return true;
}

// Worker 启动时把隐藏的父区间补进算子名，前向只查表。例如第 12 层的 Decode：
//   阶段和层都显示 → matmul                 只显示阶段 → layer.12.matmul
//   只显示层       → decode.matmul          都不显示   → decode.layer.12.matmul
void RegisterLayers(int count) {
    if (filters.restrict_layers) {
        filters.selected_layers.assign(count, false);
        for (int layer : filters.requested_layers) {
            if (layer >= count) throw std::invalid_argument("Profile layer exceeds model depth: " + std::to_string(layer));
            filters.selected_layers[layer] = true;
        }
    }
    const auto active = detail::enabled | filters.conditional;
    const bool show_layer = active & Bit(Tag::Layer);
    if (show_layer) {
        while (labels.layers.size() < static_cast<std::size_t>(count)) {
            auto name = "layer." + std::to_string(labels.layers.size());
            labels.layers.push_back(nvtxDomainRegisterStringA(labels.domain, name.c_str()));
        }
    }
    if (!(active & (Bit(Tag::Count) - Bit(Tag::Add)))) return;
    // 第 0 行保留原名。需要补前缀的阶段以 phase_rows[phase] 为基准行，层外算子直接用它。
    // 显示层区间时，层内也用基准行；否则层 i 用基准行 + i + 1，未选中的层也占行。
    auto& rows = labels.rows;
    rows.resize(1);
    const auto defaults = rows.front();
    for (auto phase : {Tag::Prefill, Tag::Decode, Tag::Mixed}) {
        const bool show_phase = detail::enabled & Bit(phase);
        if (!(filters.phases & Bit(phase)) || (show_phase && show_layer)) continue;
        const auto index = static_cast<unsigned>(phase);
        labels.phase_rows[index] = static_cast<unsigned>(rows.size());
        for (int layer = -1; layer < (show_layer ? 0 : count); ++layer) {
            rows.push_back(defaults);
            if (!show_layer && filters.restrict_layers && (layer < 0 || !filters.selected_layers[layer])) continue;
            std::string prefix;
            if (!show_phase) prefix = std::string(names[index]) + ".";
            if (layer >= 0) prefix += "layer." + std::to_string(layer) + ".";
            if (prefix.empty()) continue;
            for (auto i = static_cast<unsigned>(Tag::Add); i < std::size(names); ++i) {
                if (!(active & Bit(static_cast<Tag>(i)))) continue;
                rows.back()[i] = nvtxDomainRegisterStringA(labels.domain, (prefix + names[i]).c_str());
            }
        }
    }
}

void detail::Push(Tag tag, int layer) {
    nvtxEventAttributes_t attr{};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    attr.message.registered = labels.rows[current.label_row][static_cast<unsigned>(tag)];
    if (layer >= 0) {
        attr.message.registered = labels.layers[layer];
        attr.payloadType = NVTX_PAYLOAD_TYPE_INT32;
        attr.payload.iValue = layer;
    }
    nvtxDomainRangePushEx(labels.domain, &attr);
}

void detail::Pop() {
    nvtxDomainRangePop(labels.domain);
}

Context::Context(const ModelInput& input) {
    if (!filters.conditional && !(detail::enabled & filters.phases) && labels.rows.size() <= 1) return;
    const auto& batches = input.batches();
    const bool decode = batches.front().is_decode();
    const bool mixed = std::any_of(batches.begin(), batches.end(), [decode](const ModelInputItem& item) {
        return item.is_decode() != decode;
    });
    const auto phase = mixed ? Tag::Mixed : (decode ? Tag::Decode : Tag::Prefill);
    // phase 决定批次是否匹配，system 决定是否画阶段区间。限定层号时，层外的 LM Head 等不匹配。
    const bool match = (filters.phases & Bit(phase)) != 0;
    detail::current.label_row = labels.phase_rows[static_cast<unsigned>(phase)];
    detail::current.in_layer = match ? filters.conditional : 0;
    detail::current.visible = filters.restrict_layers ? 0 : detail::current.in_layer;
    pushed_ = match && (detail::enabled & Bit(phase));
    if (pushed_) {
        detail::Push(phase);
        if (mixed) {
            std::size_t prompt = 0, generation = 0;
            for (const auto& item : batches) {
                (item.is_decode() ? generation : prompt) += item.num_input_tokens();
            }
            MarkTokens(labels.prefill_tokens, prompt);
            MarkTokens(labels.decode_tokens, generation);
        }
    }
}

Context::Context(int layer) {
    if (filters.restrict_layers) detail::current.visible = filters.selected_layers[layer] ? detail::current.in_layer : 0;
    if (detail::current.label_row && !((detail::enabled | filters.conditional) & Bit(Tag::Layer))) {
        detail::current.label_row += layer + 1;
    }
    pushed_ = (detail::enabled | detail::current.visible) & Bit(Tag::Layer);
    if (pushed_) detail::Push(Tag::Layer, layer);
}

Context::~Context() {
    if (pushed_) detail::Pop();
    detail::current = previous_;
}

} // namespace mtensor::profile
