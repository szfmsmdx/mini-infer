#pragma once

#include <utility>
#include <nlohmann/json.hpp>

#include "mini_infer/tokenizer/gpt2_tokenizer.h"

// 测试模型只需要少量词条。各用例指定与模型匹配的 ByteLevel 词表和合并顺序。
inline mtensor::GPT2Tokenizer MakeGPT2Tokenizer(nlohmann::json vocab, nlohmann::json merges = nlohmann::json::array()) {
    using Json = nlohmann::json;
    const Json config{{"tokenizer_class", "GPT2Tokenizer"}, {"add_prefix_space", false}};
    const Json tokenizer{
        {"normalizer", nullptr},
        {"post_processor", nullptr},
        {"pre_tokenizer", {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", true}}},
        {"decoder", {{"type", "ByteLevel"}}},
        {"added_tokens", Json::array()},
        {"model", {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", std::move(merges)}}}};
    return mtensor::GPT2Tokenizer(config, tokenizer);
}
