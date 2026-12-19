#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// 从模型目录或独立分词器目录读取 Hugging Face 的 tokenizer_config.json 和 tokenizer.json。
std::unique_ptr<Tokenizer> LoadTokenizer(const std::filesystem::path& path);

} // namespace mtensor
