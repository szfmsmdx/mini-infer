#include <algorithm>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <nlohmann/json.hpp>
#include <utf8proc.h>

#include "mini_infer/tokenizer/gpt2_tokenizer.h"

namespace mtensor {
namespace {

using Json = nlohmann::json;
using TokenId = Tokenizer::TokenId;

// 先扩展到 64 位再左移，左右 token ID 分别占高、低 32 位，作为有序对的查询键。
std::uint64_t PairKey(TokenId left, TokenId right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

// GPT-2 将不能直接显示的字节依次映射到 U+0100 起的字符，例如空格对应 Ġ。
std::array<int, 324> ByteDecoder() {
    std::array<int, 324> bytes;
    bytes.fill(-1);
    int next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        bytes[visible ? b : next++] = b;
    }
    return bytes;
}

utf8proc_int32_t ReadChar(std::string_view text, std::size_t& offset) {
    utf8proc_int32_t codepoint;
    const auto* data = reinterpret_cast<const utf8proc_uint8_t*>(text.data() + offset);
    const auto size = utf8proc_iterate(data, static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
    if (size <= 0) throw std::invalid_argument("Invalid UTF-8 in tokenizer input");
    offset += size;
    return codepoint;
}

enum class Kind { kLetter,
                  kNumber,
                  kSpace,
                  kOther };

Kind Classify(utf8proc_int32_t c) {
    const auto category = utf8proc_category(c);
    if (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) return Kind::kLetter;
    if (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO) return Kind::kNumber;
    if ((category >= UTF8PROC_CATEGORY_ZS && category <= UTF8PROC_CATEGORY_ZP) ||
        (c >= 9 && c <= 13) || c == 0x85) return Kind::kSpace;
    return Kind::kOther;
}

// 按 ByteLevel 的 GPT-2 规则切分当前片段。
std::size_t PieceLength(std::string_view text) {
    if (text.front() == '\'') {
        for (std::string_view suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
            if (text.substr(0, suffix.size()) == suffix) return suffix.size();
        }
    }

    std::size_t pos = 0;
    const auto first = ReadChar(text, pos);
    auto kind = Classify(first);
    if (first == ' ' && pos < text.size()) {
        auto next = pos;
        const auto following = Classify(ReadChar(text, next));
        if (following != Kind::kSpace) {
            kind = following;
            pos = next;
        }
    }

    // 连续空白后还有内容时，最后一个空白留给下一段。只有普通空格能和下一段合并。
    std::size_t previous = 0;
    while (pos < text.size()) {
        auto next = pos;
        const auto following = Classify(ReadChar(text, next));
        if (following != kind) {
            if (kind == Kind::kSpace && previous) return previous;
            break;
        }
        previous = pos;
        pos = next;
    }
    return pos;
}

TokenId ReadId(const Json& value, std::size_t size) {
    if (!value.is_number_integer() || value < 0 || value >= size) throw std::invalid_argument("Invalid GPT2 token ID");
    return value.get<TokenId>();
}

} // namespace

GPT2Tokenizer::GPT2Tokenizer(const Json& config, const Json& tokenizer)
    : Tokenizer(config) {
    const auto& model = tokenizer.at("model");
    const auto& pre = tokenizer.at("pre_tokenizer");
    const auto& post = tokenizer.at("post_processor");
    if (model.at("type") != "BPE" || tokenizer.at("decoder").at("type") != "ByteLevel" ||
        !tokenizer.at("normalizer").is_null() || (!post.is_null() && post.at("type") != "ByteLevel") ||
        model.value("byte_fallback", false) || model.value("ignore_merges", false) ||
        (model.contains("dropout") && !model["dropout"].is_null() && model["dropout"] != 0)) {
        throw std::invalid_argument("Unsupported GPT2 tokenizer pipeline");
    }
    const Json* byte_level = &pre;
    if (pre.at("type") == "Sequence") {
        const auto& steps = pre.at("pretokenizers");
        if (steps.size() != 2 || steps.at(0).at("type") != "Digits" || !steps.at(0).at("individual_digits").get<bool>()) {
            throw std::invalid_argument("Unsupported GPT2 pre-tokenizer sequence");
        }
        split_digits_ = true;
        byte_level = &steps.at(1);
    }
    if (byte_level->at("type") != "ByteLevel" || !byte_level->value("use_regex", true)) {
        throw std::invalid_argument("Expected the GPT2 ByteLevel pre-tokenizer");
    }
    add_prefix_space_ = config.value("add_prefix_space", byte_level->value("add_prefix_space", false));

    const auto& vocab = model.at("vocab");
    const auto& added = tokenizer.at("added_tokens");
    const auto& merges = model.at("merges");
    if (!vocab.is_object() || vocab.empty() || !added.is_array() || !merges.is_array() ||
        vocab.size() + added.size() > static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
        throw std::invalid_argument("Invalid GPT2 vocabulary or merges");
    }
    // 普通和额外 token 共用 vocabulary_。先按原 ID 存入额外 token 的原文，added_tokens_ 只记 ID。
    vocabulary_.resize(vocab.size());
    for (const auto& token : added) {
        if (token.value("single_word", false) || token.value("lstrip", false) || token.value("rstrip", false)) {
            throw std::invalid_argument("Unsupported GPT2 added token flags");
        }
        const auto id = ReadId(token.at("id"), vocab.size() + added.size());
        const auto& content = token.at("content").get_ref<const std::string&>();
        if (vocabulary_.size() <= static_cast<std::size_t>(id)) vocabulary_.resize(id + 1);
        if (content.empty() || !vocabulary_[id].empty()) throw std::invalid_argument("Invalid GPT2 added token");
        vocabulary_[id] = content;
        added_tokens_.push_back(id);
    }
    // 同一位置能匹配多个额外 token 时，优先选最长的。
    std::sort(added_tokens_.begin(), added_tokens_.end(), [&](TokenId a, TokenId b) {
        return vocabulary_[a].size() > vocabulary_[b].size();
    });

    // 将普通词条还原成原始字节串；单字节词条还要反向填入 byte_ids_，作为 BPE 的起点。
    const auto decoder = ByteDecoder();
    byte_ids_.fill(-1);
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const auto id = ReadId(it.value(), vocabulary_.size());
        auto& bytes = vocabulary_[id];
        if (!bytes.empty()) {
            if (bytes != it.key()) throw std::invalid_argument("Conflicting GPT2 token IDs");
            continue;
        }
        for (std::size_t pos = 0; pos < it.key().size();) {
            const auto c = ReadChar(it.key(), pos);
            if (static_cast<std::size_t>(c) >= decoder.size() || decoder[c] < 0) {
                throw std::invalid_argument("Invalid GPT2 ByteLevel symbol");
            }
            bytes.push_back(static_cast<char>(decoder[c]));
        }
        if (bytes.size() == 1) byte_ids_[static_cast<unsigned char>(bytes.front())] = id;
    }
    for (const auto& bytes : vocabulary_) {
        if (bytes.empty()) throw std::invalid_argument("Missing GPT2 vocabulary entry");
    }

    // 合并优先级取决于 merges 中的位置，合并后的 ID 则由词表指定。
    merges_.reserve(merges.size());
    for (const auto& rule : merges) {
        std::string left, right;
        if (rule.is_string()) {
            const auto& pair = rule.get_ref<const std::string&>();
            const auto space = pair.find(' ');
            if (space == std::string::npos) throw std::invalid_argument("Invalid GPT2 merge");
            left = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else if (rule.is_array() && rule.size() == 2) {
            left = rule[0].get<std::string>();
            right = rule[1].get<std::string>();
        } else {
            throw std::invalid_argument("Invalid GPT2 merge");
        }
        const auto key = PairKey(vocab.at(left).get<TokenId>(), vocab.at(right).get<TokenId>());
        const auto id = vocab.at(left + right).get<TokenId>();
        if (!merges_.emplace(key, Merge{merges_.size(), id}).second) throw std::invalid_argument("Duplicate GPT2 merge");
    }
    config_json_ = config.dump();
    tokenizer_json_ = tokenizer.dump();
}

int GPT2Tokenizer::vocab_size() const {
    return static_cast<int>(vocabulary_.size());
}

std::vector<Tokenizer::TokenId> GPT2Tokenizer::encode(std::string_view text) const {
    std::vector<TokenId> ids;
    ids.reserve(text.size());
    // 片段内用下标串成双向链表，合并时只改相邻链接，堆中记录的下标不变。
    struct Symbol {
        TokenId id;
        std::size_t prev;
        std::size_t next;
    };
    using Candidate = std::pair<std::size_t, std::size_t>; // rank, left
    std::vector<Symbol> symbols;
    std::vector<Candidate> candidates;
    // 最小堆按 (rank, 左侧下标) 选下一对，优先级相同时先合并左边。
    const auto offer = [&](std::size_t left) {
        const auto right = symbols[left].next;
        if (right == symbols.size()) return;
        const auto it = merges_.find(PairKey(symbols[left].id, symbols[right].id));
        if (it == merges_.end()) return;
        candidates.emplace_back(it->second.rank, left);
        std::push_heap(candidates.begin(), candidates.end(), std::greater<Candidate>{});
    };
    const auto encode_piece = [&](std::string_view piece) {
        symbols.clear();
        for (unsigned char byte : piece) {
            const auto id = byte_ids_[byte];
            if (id < 0) throw std::invalid_argument("Byte outside GPT2 vocabulary: " + std::to_string(byte));
            const auto i = symbols.size();
            symbols.push_back({id, i == 0 ? piece.size() : i - 1, i + 1});
        }
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) offer(i);
        // 合并后只补入两侧的新候选，旧候选留到出堆时再检查是否仍然有效。
        while (!candidates.empty()) {
            std::pop_heap(candidates.begin(), candidates.end(), std::greater<Candidate>{});
            const auto [rank, left] = candidates.back();
            candidates.pop_back();
            auto& current = symbols[left];
            if (current.next == symbols.size()) continue;
            auto& right = symbols[current.next];
            const auto it = merges_.find(PairKey(current.id, right.id));
            if (it == merges_.end() || it->second.rank != rank) continue; // 邻居已被其他候选合并。
            current.id = it->second.id;
            current.next = right.next;
            right.next = symbols.size();
            if (current.next != symbols.size()) symbols[current.next].prev = left;
            if (current.prev != symbols.size()) offer(current.prev);
            offer(left);
        }
        for (std::size_t i = 0; i < symbols.size(); i = symbols[i].next) ids.push_back(symbols[i].id);
    };

    const auto encode_byte_level = [&](std::string_view part) {
        std::string prefixed;
        if (add_prefix_space_ && !part.empty() && part.front() != ' ') {
            prefixed = " ";
            prefixed.append(part);
            part = prefixed;
        }
        while (!part.empty()) {
            const auto size = PieceLength(part);
            encode_piece(part.substr(0, size));
            part.remove_prefix(size);
        }
    };
    const auto encode_text = [&](std::string_view part) {
        if (!split_digits_) return encode_byte_level(part);

        // Digits 先切出每个数字，ByteLevel 再对每个数字和相邻的非数字片段分别处理前导空格。
        std::size_t start = 0;
        for (std::size_t pos = 0; pos < part.size();) {
            const auto digit = pos;
            if (Classify(ReadChar(part, pos)) != Kind::kNumber) continue;
            if (start < digit) encode_byte_level(part.substr(start, digit - start));
            encode_byte_level(part.substr(digit, pos - digit));
            start = pos;
        }
        if (start < part.size()) encode_byte_level(part.substr(start));
    };

    // 额外 token 直接输出原 ID，只有它们之间的普通文本才做预分词和 BPE 合并。
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto it = std::find_if(added_tokens_.begin(), added_tokens_.end(), [&](TokenId id) {
            const auto& token = vocabulary_[id];
            return text[pos] == token.front() && text.substr(pos, token.size()) == token;
        });
        if (it == added_tokens_.end()) {
            ++pos;
            continue;
        }
        encode_text(text.substr(start, pos - start));
        ids.push_back(*it);
        pos += vocabulary_[*it].size();
        start = pos;
    }
    encode_text(text.substr(start));
    return ids;
}

std::string GPT2Tokenizer::decode(const std::vector<TokenId>& ids) const {
    std::string bytes;
    for (const auto id : ids) bytes += vocabulary_.at(id);
    return bytes;
}

void GPT2Tokenizer::save(const std::filesystem::path& directory) const {
    std::filesystem::create_directories(directory);
    for (const auto* name : {"tokenizer.json", "tokenizer_config.json"}) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(directory / name, std::ios::binary);
        file << (std::string_view(name) == "tokenizer.json" ? tokenizer_json_ : config_json_) << '\n';
        file.close();
    }
}

} // namespace mtensor
