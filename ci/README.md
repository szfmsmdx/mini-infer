# PR 检查

GitHub 在 PR 打开或更新时运行 `C++ correctness`。分支保护沿用已有的必需检查 `cpp-correctness`。新 push 取消同一 PR 的旧运行。

| 顺序 | 检查 | 通过条件 |
| --- | --- | --- |
| 1 | lint、编译 | Clang 18 检查改动行的格式和 CPU C++ 静态诊断。CPU 库、示例、测试全部编译成功。CUDA 源码参加格式检查。 |
| 2 | 行覆盖率 | GCC Debug 插桩，执行原生 CPU CTest，再由 gcovr 生成 XML 和文本报告。新增或修改的可执行行至少 70%，全量可测行至少 60%。 |
| 3 | 正确性 | 对 GitHub 生成的候选合并提交重新构建 Release，运行完整 CPU CTest，包含 PyTorch 精度对照。失败或跳过都不能通过。 |
| 4 | 覆盖率特批（按需） | 正确性测试通过后，需要特批的 PR 才进入审批。批准后，必需检查 `cpp-correctness` 才能通过。 |

**格式来源。** [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/.clang-format) 同样用四空格、同一行左花括号、namespace 顶格。mini-infer 保留 `Tensor&` 写法和项目头文件的依赖顺序，formatter 不重排 include。[PyTorch](https://github.com/pytorch/pytorch/blob/main/.clang-tidy) 使用 bugprone、performance 和重复 include 检查。这里先选 sizeof、memset、移动后使用等具体规则，不强制改名或使用 C++20。旧代码随所在行的改动逐步检查。

**覆盖范围。** 分母取自 `src/`、`include/`、`examples/` 的 CPU 编译报告，同一文件同一行只计一次；测试、第三方库和构建产物排除。增量使用 PR head 相对目标分支共同祖先的新增行，与该 head 的可执行行求交。删除行不计入分母。Git 识别为改名时，比较改名前后的文件内容，只有实际编辑的行计入增量。增量可执行行数为 0 时，`PR additions` 显示 N/A，该 PR 需要特批。纯文档和仅修改 CI 配置的 PR 都属于这种情况。全量覆盖率仍会计算，报告可在 run 的 Summary 和 `cpu-line-coverage` artifact 查看。

GitHub 托管的 Ubuntu runner 无 GPU。生产 `.cu/.cuh` 的新增、修改、删除或改名均需特批。混合 C++ 文件按变更前后两份源码检查：在受 `ENABLE_CUDA`、`__CUDACC__` 或 `__CUDA_ARCH__` 控制的条件组中改动代码或指令，也需特批（区分 `#ifdef`/`#ifndef` 的 CPU 与 CUDA 分支，复合 CUDA 条件保守处理，忽略空行与纯注释）。缺少 CPU 测量的改动生产文件仍需特批。请在相关 PR 附上 GPU 验证结果。基础设施错误、覆盖率采集测试失败、空报告直接阻断流程。

**特批按钮。** 当覆盖率低于门槛、`PR additions` 为 N/A、含 CUDA 改动或缺少 CPU 测量时，GitHub 会在正确性测试通过后请求特批。在 PR → Checks → 当前 Actions run 查看 `correctness` 结果，再打开 **Review deployments**，选 `coverage-exception` 并批准或拒绝。环境的唯一 required reviewer 是仓库所有者，允许审自己的 PR，禁用管理员直接跳过。批准仅对当前运行生效。[GitHub 审批说明](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments)

**合入后回归。** `main` 的 push 仍计算并公布覆盖率，采集成功后直接运行 Release 测试。人工覆盖率审批仅作用于 PR。

**审查状态。** GitHub 的 Draft 已是 open PR。默认分支上的 `Mark tested draft ready` 使用成功运行关联的唯一 PR 编号，并复核其目标分支、当前 head 和 Draft 状态。关联为空或有歧义时保留 Draft，不 checkout PR 代码。首次引入这个工作流的 PR 需要在验证通过后手动转 Ready；合并决定由用户作出。
