#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// 保留早期按语料学习合并规则的实现，不参与库构建。
class BPETokenizer final : public Tokenizer {
public:
    using Merge = std::pair<TokenId, TokenId>;

    // 基础 ID 0–255 对应原始字节，新 ID 按合并顺序分配。
    BPETokenizer(std::string_view corpus, int target_vocab_size);
    explicit BPETokenizer(const std::vector<Merge>& merges);

    int vocab_size() const override;
    const std::vector<Merge>& merges() const { return merges_; }
    std::vector<TokenId> encode(std::string_view text) const override;
    std::string decode(const std::vector<TokenId>& ids) const override;

    void save(const std::filesystem::path& directory) const override;

private:
    void AddMerge(Merge pair);

    std::vector<std::string> vocabulary_;
    std::vector<Merge> merges_;
    std::map<Merge, TokenId> merge_ids_;
};

}  // namespace mtensor
