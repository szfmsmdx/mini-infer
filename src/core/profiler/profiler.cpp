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
    "greedy_sample", "sum", "mean", "min", "max", "cross_entropy", "cast"};
static_assert(std::size(names) == static_cast<unsigned>(Tag::Count) && std::size(names) < 64);

nvtxDomainHandle_t domain;
// 第 0 行是原名。缺少上层区间时，按阶段、层号预先补齐算子名。
std::vector<std::array<nvtxStringHandle_t, std::size(names)>> labels;
std::array<unsigned, std::size(names)> phase_rows{};
std::vector<nvtxStringHandle_t> layer_labels;
nvtxStringHandle_t prefill_tokens, decode_tokens;
std::uint64_t phases = 0;
std::uint64_t filtered = 0;
bool restrict_layers = false;
std::vector<int> requested_layers;
std::vector<bool> selected_layers;

std::uint64_t Select(const YAML::Node& config, const char* key, Tag first, Tag end) {
    const auto selection = GetNode(config, key);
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
    nvtxDomainMarkEx(domain, &attr);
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
    phases = Select(config, "phase", Tag::Prefill, Tag::Forward);
    const auto indices = GetNode(config, "layers");
    restrict_layers = !indices.IsScalar() || indices.Scalar() != "all";
    if (restrict_layers) {
        if (!indices.IsSequence()) throw std::invalid_argument("layers expects all or a list of layer indices");
        requested_layers = indices.as<std::vector<int>>();
        if (std::any_of(requested_layers.begin(), requested_layers.end(), [](int i) { return i < 0; })) {
            throw std::invalid_argument("Layer indices must be nonnegative");
        }
    }

    // 不限阶段和层号的标签走全局常量掩码；其余只在对应执行上下文中开放。
    detail::enabled = system;
    const char* tool = std::getenv("MINI_INFER_PROFILE_TOOL");
    if (tool && std::string_view(tool) == "ncu") detail::enabled |= Bit(Tag::Measure);
    if (restrict_layers || phases != Bit(Tag::Forward) - Bit(Tag::Prefill))
        filtered = compute;
    else
        detail::enabled |= compute;

    domain = nvtxDomainCreateA("mini_infer");
    labels.resize(1);
    for (std::size_t i = 0; i < std::size(names); ++i) {
        labels[0][i] = nvtxDomainRegisterStringA(domain, names[i]);
    }
    prefill_tokens = nvtxDomainRegisterStringA(domain, "prefill_tokens");
    decode_tokens = nvtxDomainRegisterStringA(domain, "decode_tokens");
    return true;
}

// Worker 启动时准备名称，Timeline 缩放后直接显示层号，前向不构造字符串。
void RegisterLayers(int count) {
    if (restrict_layers) {
        selected_layers.assign(count, false);
        for (int layer : requested_layers) {
            if (layer >= count) throw std::invalid_argument("Profile layer exceeds model depth: " + std::to_string(layer));
            selected_layers[layer] = true;
        }
    }
    const auto active = detail::enabled | filtered;
    const bool show_layer = active & Bit(Tag::Layer);
    if (show_layer) {
        while (layer_labels.size() < static_cast<std::size_t>(count)) {
            auto name = "layer." + std::to_string(layer_labels.size());
            layer_labels.push_back(nvtxDomainRegisterStringA(domain, name.c_str()));
        }
    }
    if (!(active & (Bit(Tag::Count) - Bit(Tag::Add)))) return;
    labels.resize(1);
    const auto defaults = labels.front();
    for (auto phase : {Tag::Prefill, Tag::Decode, Tag::Mixed}) {
        const bool show_phase = detail::enabled & Bit(phase);
        if (!(phases & Bit(phase)) || (show_phase && show_layer)) continue;
        const auto index = static_cast<unsigned>(phase);
        phase_rows[index] = static_cast<unsigned>(labels.size());
        // 首行用于层外的算子，其余每层一行。保留可见的父标签，不重复拼进名称。
        for (int layer = -1; layer < (show_layer ? 0 : count); ++layer) {
            labels.push_back(defaults);
            if (!show_layer && restrict_layers && (layer < 0 || !selected_layers[layer])) continue;
            std::string prefix;
            if (!show_phase) prefix = std::string(names[index]) + ".";
            if (layer >= 0) prefix += "layer." + std::to_string(layer) + ".";
            if (prefix.empty()) continue;
            for (auto i = static_cast<unsigned>(Tag::Add); i < std::size(names); ++i) {
                if (!(active & Bit(static_cast<Tag>(i)))) continue;
                labels.back()[i] = nvtxDomainRegisterStringA(domain, (prefix + names[i]).c_str());
            }
        }
    }
}

void detail::Push(Tag tag, int layer) {
    nvtxEventAttributes_t attr{};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    attr.message.registered = labels[current.label_row][static_cast<unsigned>(tag)];
    if (layer >= 0) {
        attr.message.registered = layer_labels[layer];
        attr.payloadType = NVTX_PAYLOAD_TYPE_INT32;
        attr.payload.iValue = layer;
    }
    nvtxDomainRangePushEx(domain, &attr);
}

void detail::Pop() {
    nvtxDomainRangePop(domain);
}

Context::Context(const ModelInput& input) {
    if (!filtered && !(detail::enabled & phases) && labels.size() <= 1) return;
    const auto& batches = input.batches();
    const bool decode = batches.front().is_decode();
    const bool mixed = std::any_of(batches.begin(), batches.end(), [decode](const ModelInputItem& item) {
        return item.is_decode() != decode;
    });
    const auto phase = mixed ? Tag::Mixed : (decode ? Tag::Decode : Tag::Prefill);
    const bool match = (phases & Bit(phase)) != 0;
    detail::current.label_row = phase_rows[static_cast<unsigned>(phase)];
    detail::current.in_layer = match ? filtered : 0;
    detail::current.visible = restrict_layers ? 0 : detail::current.in_layer;
    pushed_ = match && (detail::enabled & Bit(phase));
    if (pushed_) {
        detail::Push(phase, -1);
        if (mixed) {
            std::size_t prompt = 0, generation = 0;
            for (const auto& item : batches) {
                (item.is_decode() ? generation : prompt) += item.num_input_tokens();
            }
            MarkTokens(prefill_tokens, prompt);
            MarkTokens(decode_tokens, generation);
        }
    }
}

Context::Context(int layer) {
    if (restrict_layers) detail::current.visible = selected_layers[layer] ? detail::current.in_layer : 0;
    if (detail::current.label_row && !((detail::enabled | filtered) & Bit(Tag::Layer))) {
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
