# mini_infer 协作约定

这是一个用 C++17 从零实现的大模型框架，用来学习现代推理框架。按需实现 Tensor、CPU/CUDA 算子、自动微分、模型和运行时，不追求完整对齐 PyTorch。

## 协作与改动范围

- 新会话先看 `git status --short` 和相关源码，不覆盖用户的未提交改动。交付时区分本地改动和已推送的改动。
- 讨论、设计对齐和审阅不改文件；用户明确要求后才修改。用户打算自己写的部分，以引导和审查为主。
- 正式写代码前，先与用户确认模糊或尚未理解的需求。实现中遇到问题或设计不清时，及时说明受影响的部分和待确认的选择；确认后再改这部分。
- 解释 C++ 新语法时，用当前代码举例，交代数据所有权、调用方式和为什么这样写。
- **未经用户明确同意，不修改任何 `README.md`。** 获准后只改指定范围，想改其他内容先问用户。
- **单测和回归由用户发起。** 改完先汇报；等用户明确要求，再验证这批改动。

## 文档写法

- 中文技术说明用短句，按代码、数据流和可核对的结果来写；一个意思讲完就分段。使用 `concise-tech-docs-zh` 或 `shuorenhua` 前，先读对应的 `SKILL.md`。
- 链接默认放在文末的「参考链接」。正文确需放链接时，在相关段落后单列无序列表。每项一个链接，不嵌进正文句子或表格，不用 `链接 A · 链接 B` 串联。

## Git 与 PR

### 分支与权限

- 新的代码、测试、文档或 CI 改动从最新的 `origin/main` 建独立分支，不直接推送 `main`。
- **创建 PR（包括 Draft）必须得到用户明确同意。** 可以先说明范围、提议开 PR，但未获同意不创建，也不为开 PR 提前推送。用户正在审阅的改动留在本地，除非用户明确要求推送。
- 获准后用 `gh` 创建以 `main` 为目标的 PR，写清改动范围、已完成的验证和未验证项。由用户审核并决定是否合并，助手不代为审批、合并或开启自动合并。

### 提交

- 标题用 `[类型] 概述`，重构用 `[refact] 概述`。标题后空一行，正文用有序列表说明改动、验证结果和未完成项。
- 按当次任务范围判断是否完成。改动未完成、必要验证未通过或未执行时，不提交或推送，除非用户明确要求提交或推送当前快照。这类提交在类型后加 `WIP:`，正文写清未完成项和验证情况。
- 同一功能的实现、修复、测试和文档尽量放在一条提交里。只有核对 `HEAD` 确属同一功能的 WIP 后才 amend；完成时更新标题和正文。独立任务不改写其他功能的 WIP。
- 提交前核对暂存内容，不混入无关或未授权的改动。需要改写已推送的提交时，先核对远端状态，用 `--force-with-lease`，不用 `--force`。
- 用户当次指定的提交范围、格式和方式优先。完成状态或待提交范围不清楚时，先问用户。

### CI 与审查

- **每次推送 PR 分支前（包括首次推送），先在本地跑 lint。** 获取最新 `origin/main`，在仓库根目录用 Clang 18 和当前 CPU 构建的 `compile_commands.json` 执行 `python ci/quality.py lint origin/main build/lint`。脚本检查到本地 `HEAD` 为止的整个 PR 差异；待推送的修复须已纳入该提交。未跑或未通过就不推送。
- PR 更新和 `main` 的 push 触发 `C++ correctness`。覆盖率特批和 Draft 转 Ready 的条件见 `ci/README.md`；CI 不负责触发 Codex 审查。
- 合入前，确认当前 PR head 对应的必需检查 `cpp-correctness` 已通过，Codex 也已审查同一个 head。
- 为 `szfmsmdx/mini-infer` 的 Codex Code Review 选用 `All PRs` 和 `On every push`。自动审查没触发时，在 PR 评论 `@codex review` 补审。

## 代码实现与审查

### 实现约定

- 优先选易读、易验证的实现。不为抽象新增包装层、宏、模板或文件，不随意改已有的命名、注释和接口语义。
- `include/mini_infer/` 放公开头文件，`src/` 放库内部实现。`src/ops/` 校验参数、准备输出并通过 `KernelTable` 分发；反向节点在算子入口挂接，CPU/CUDA 后端只计算、不建图。同一算子在同一设备上的专用前后向内核放在同一文件。
- C/C++ 源文件和头文件（含 `.cu`、`.cuh`）先放系统、标准库和第三方 `#include <...>`，空一行再放项目 `#include "..."`；组内不空行。实现文件对应的头文件放在项目组首位，其余按依赖顺序排。
- `#pragma once` 放在头文件开头，与 include 区域空一行。`namespace` 内不额外缩进，类和函数体照常缩进。整理格式不改接口和行为。

### 审查要点

- 对照相邻实现检查命名、include 顺序和公开接口边界；核对 CPU/CUDA 分支、CMake 注册和测试引用。
- 沿输入校验、内核执行和反向传播查行为回归、隐式副作用和不必要的跨模块依赖。优先复用已有的校验、布局遍历、复制和版本检查。
- 跟踪 Tensor 视图、CUDA 分配及其他资源在失败、拷贝、迁移和原地写入后的所有权与状态。
- 每条发现写清文件和行号、触发条件、后果及最小修法。没有可操作的问题就直说，不把个人风格当作缺陷。

## 构建与验证

- CMake 库目标为 `mini_infer`，构建产物放在 Git 忽略的 `build/`。
- CMake 检测到 CUDA Toolkit 12.4+ 和可用编译器时启用 CUDA，否则构建 CPU 版。默认 CUDA 架构为 SM80。用 `nvcc --version` 查 Toolkit，用 `nvidia-smi` 查 GPU。
- Windows 上按需用 `cmake/windows-cuda.cmake` 接入本机 CUDA toolset；该文件不入库。
- `test.sh` 构建并运行 CTest。`setup.ipynb` 在 Colab 用远端 `main` 做 CUDA 测试和基准，不用于验证本地未推送的改动。

## 参考链接

- [项目结构与用法](README.md)
- [Tensor 存储、布局与迁移](src/core/tensor/README.md)
- [算子入口与后端](src/ops/README.md)
- [Autograd 与版本检查](src/core/autograd/README.md)
- [GPT 训练、checkpoint 与续写](examples/nanogpt/README.md)
- [构建、测试与基准](tests/README.md)
- [CI、覆盖率特批和 Draft 状态](ci/README.md)
- [Codex Code Review 设置](https://chatgpt.com/settings/code-review)
