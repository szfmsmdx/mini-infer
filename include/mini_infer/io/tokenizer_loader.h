#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

// 从模型目录或独立 tokenizer 目录加载，不读取模型权重。
std::unique_ptr<Tokenizer> LoadTokenizer(const std::filesystem::path& path);

} // namespace mtensor
