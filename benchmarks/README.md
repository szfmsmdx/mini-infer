# 离线推理基准

从仓库根目录运行，不需要 HTTP 服务。选测试时先看要测哪一层：

```text
examples/smollm.yaml                  模型目录、设备和资源预算
  └── benchmark → benchmarks/benchmark.yaml
        ├── latency                   单序列模型执行
        └── throughput
              ├── fixed               固定 B 条序列 → Worker，无采样
              └── continuous          一次提交所有请求 → Engine 逐轮调度、采样、补位
```

单序列与固定批量使用合成 token、独立 KV 页，直接调用 `Worker::execute()`。连续批处理走正常的 `Engine::submit()` 和 `step()`。模型加载、显存试跑、预热、分词和文本解码不计入结果。算子级测试仍在 `tests/benchmarks/`。

## 第一次运行

1. 将 HuggingFaceTB/SmolLM2-135M-Instruct 的 `config.json`、`model.safetensors` 和 `generation_config.json` 放在 `build/models/SmolLM2-135M-Instruct/`。也可以在主配置里指定其他受支持的 Llama 或 GPT checkpoint。
2. 选择设备。示例使用 CUDA；仅跑 CPU 时把 `setting.device` 改为 `cpu`。CUDA 构建建议指定实际架构，例如 RTX 3090 用 `-DCMAKE_CUDA_ARCHITECTURES=86`。
3. 构建两个程序。下面用 Ninja，单独构建 mini-infer 不会下载 llama.cpp。

```sh
cmake -S . -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_INFERENCE_BENCHMARKS=ON
cmake --build build/bench --target latency throughput
./build/bench/benchmarks/latency --config examples/smollm.yaml
./build/bench/benchmarks/throughput --config examples/smollm.yaml
```

Windows 使用 Visual Studio 生成器时，配置命令去掉 `-G Ninja`，构建时加 `--config Release`，程序位于 `build/bench/benchmarks/Release/`。

完整示例有 22 组单序列测试、16 组固定批量和 2 组连续批处理，每组预热 1 次、测量 5 次。只想先验证链路，可将以下内容保存到 `build/quick.yaml`，把主配置的 `benchmark` 改为 `"../build/quick.yaml"`：

```yaml
warmup: 1
repeat: 2
output: {format: md, output_dir: ./results}
latency:
  prefill: [32]
  decode: [8]
  e2e: [[32, 8]]
throughput:
  fixed: {prefill: [32], decode: [8], batch_size: [1, 2]}
  continuous:
    num_requests: 12
    ignore_eos: true
    fixed: {input_length: 32, output_length: 8}
    random: {input_length: [16, 32], output_length: [4, 8]}
```

## 两份 YAML 怎么分工

**主配置**沿用推理框架的 `model_spec` 和 `setting`。新增的 `benchmark` 只在运行基准时读取，`compare` 只供对比脚本使用。普通训练和推理不依赖这两个字段。

**负载文件**直接从 `seed`、`warmup`、`repeat`、`output`、`latency` 和 `throughput` 开始，不再套一层 `benchmark`。同一份文件可供多个模型复用。所有相对路径以**声明该路径的 YAML 所在目录**为基准。例如主配置里的模型目录相对 `examples/`，默认结果目录相对 `benchmarks/`。

| 参数 | 含义 |
|---|---|
| `seed` | mini-infer 合成 token 和长度的随机种子，默认 42 |
| `warmup` / `repeat` | 每个组合预热次数和正式测量次数，默认 1 / 5。预热可为 0，正式测量至少 1 次 |
| `output.format` | 标准输出格式，默认 `md`。可设 `json` 或 `jsonl`，命令行 `--output` 优先 |
| `output.output_dir` | 可选。设置后同步保存同名结果文件，重复运行覆盖同名文件 |

省略不需要的测试项即可。只测某一类吞吐可传 `--mode fixed` 或 `--mode continuous`。例如：

```sh
./build/bench/benchmarks/throughput --config examples/smollm.yaml --mode continuous --output json
```

## 计时和指标

使用主机单调时钟测墙钟时间。CUDA 在模型级测试的计时前、prefill 结束和每步 decode 后同步。连续批处理只在整组请求开始和结束时额外同步，不改变引擎内部的调度和采样。

### 单序列 latency

| YAML | 执行方式 | 吞吐分子 |
|---|---|---:|
| `prefill: [128]` | 一次处理 128 个输入 token | 128 |
| `decode: [64]` | 连续执行 64 次单 token 前向 | 64 |
| `e2e: [[128, 64]]` | 同一条序列先 prefill，再执行 64 步 decode | 192 |

`e2e` 只跑显式给出的长度对，不把上面两列交叉。每组测试都会遍历 `context_depth`（默认 `[0]`），先填入指定长度的 KV，再开始计时。已有 KV 不计入吞吐分子。

**模型级的 64 步 decode 和真实生成 64 个 token 是两种工作量。** 正常请求的第一个 token 来自 prefill，不发生抢占或提前停止时，再执行 63 步 decode 即可。这里的 e2e 不表示在线端到端延迟。

### 固定批量 throughput.fixed

遍历 `prefill × decode × batch_size` 的笛卡尔积。B 是同时运行的序列数，每条序列独立处理 P 个输入 token 和 D 步 decode。每轮的计算方式：

| 指标 | JSON 字段 | 计算 |
|---|---|---|
| 逻辑 KV token 数 | `n_kv` | B × (P + D)，不含页尾空位 |
| Prefill 吞吐 | `speed_pp` | B × P / `t_pp` |
| Decode 吞吐 | `speed_tg` | B × D / `t_tg` |
| 总吞吐 | `speed` | B × (P + D) / (`t_pp` + `t_tg`) |

阶段耗时单位为秒，吞吐单位为 token/s。先计算每轮速率再求平均，不用平均耗时反推速率。与上游一致，单序列计时包含构造合成 prompt；固定批量在准备好主机端 prompt 后开始计时。

### 连续批处理 throughput.continuous

每组一次性提交 `num_requests` 条请求，按实际返回的 token 统计。从首次提交前计时到队列清空并同步，包含调度、采样和结果回传。一个 step 可同时处理 prefill 和 decode，因此不拆分阶段耗时。

- `fixed`：所有请求用指定的输入长度和输出上限，仍由调度器动态组批。
- `random`：从两个闭区间分别均匀抽取输入长度和输出上限。每轮复用同组长度，预热和正式测试使用不同前缀，避免之前的 KV 命中影响输入计算量。
- `ignore_eos: true`：将 EOS 当普通 token 返回，继续生成到指定上限。若容量导致实际输出不足则报错。省略时沿用主配置 `setting.generation.ignore_eos`，框架默认关闭；普通生成保留原来的 EOS 判停行为。

表中 `req/s`、`output t/s`、`total t/s` 分别用完成请求数、实际输出 token 数、输入加实际输出 token 数除以整轮耗时。JSON 另存每轮的 `input_tokens` 和 `output_tokens`。

### 容量限制和结果文件

- 每条序列的初始深度、输入和 decode 之和不能超过模型上下文和 `max_seq_len` 的较小值。连续批处理按最大输入和最大输出检查。
- 固定批量要满足 `B ≤ max_batch_size`、`B × P ≤ max_batched_tokens`，并有足够的 KV 页。引擎不做分块 prefill，连续批处理还要求单轮 token 预算至少覆盖有效上下文长度。
- 超出预算的组合向 stderr 报告并跳过；所选测试全部不可运行时返回非零。自动对比要求两边组合完整，不会用缺失项计算相对性能。

结果文件名为 `latency`、`throughput`，指定模式时为 `throughput-fixed` 或 `throughput-continuous`。后缀由输出格式决定。JSON 是数组，JSONL 每行一个对象。单序列保留上游的 `n_prompt / n_gen / n_depth`，固定批量保留 `pp / tg / pl`。原始测量值为 `samples_ns / samples_ts`，均值和样本标准差为 `avg_ns / stddev_ns`、`avg_ts / stddev_ts`。时间为纳秒，速率为 token/s。固定批量和连续批处理的 `avg_ts` 指总吞吐。

## 和 llama.cpp 对比

先构建两个框架的工具。`BUILD_LLAMA_BENCHMARKS` 同时启用 mini-infer 基准和项目锁定版本的两个上游工具。对比脚本依赖 PyYAML。

```sh
cmake -S . -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_LLAMA_BENCHMARKS=ON
cmake --build build/bench --target latency throughput llama-bench llama-batched-bench
python -m pip install pyyaml
```

在 `compare.llama_cpp.model_path` 指定同源 GGUF。已有对应的 BF16 GGUF 可跳过转换。否则，将原模型的 tokenizer 文件也放入模型目录，按 llama.cpp 的转换要求安装对应依赖，然后执行：

```sh
python build/bench/_deps/llama_cpp-src/convert_hf_to_gguf.py build/models/SmolLM2-135M-Instruct --outtype bf16 --outfile build/models/SmolLM2-135M-Instruct-BF16.gguf
```

运行对比。使用 Visual Studio 时将 `--bin-dir` 改为 `build/bench/benchmarks/Release`。只跑 mini-infer 不需要 GGUF 或 PyYAML。

```sh
python benchmarks/compare.py --config examples/smollm.yaml --bin-dir build/bench/benchmarks
```

- 默认比较配置中存在的单序列和固定批量。也可用 `--mode latency` 或 `--mode fixed`。连续批处理没有工作量完全对应的上游 CLI，单独报告。
- `compare.llama_cpp.batch_size` 和 `ubatch_size` 分别是逻辑和物理 token 预算。并行序列数由 `throughput.fixed.batch_size` 决定。CUDA 的 `n_gpu_layers` 控制卸载层数，CPU 对比使用 0。
- **当前 KV 精度不同**：mini-infer 为 FP32，示例中的 llama.cpp 为 FP16。对比表会列出两边的 K/V 类型。两边复用长度、深度和批量配置，不要求随机 token 逐个相同。
- 上游单序列支持 0 或 1 次预热；固定批量工具自带预热，每次执行只测一轮，脚本调用 `repeat` 次再取各轮速率均值。
- `mini/llama` 是同一指标的吞吐比值。输出目录保留 `compare.md`（或 JSON、JSONL）、mini-infer 的 `latency.jsonl` 和 `throughput-fixed.jsonl`，以及上游的 `compare-latency-llama.jsonl` 和 `compare-fixed-llama.jsonl`。

## 参考链接

- [SmolLM2 主配置](../examples/smollm.yaml)
- [默认测试负载](benchmark.yaml)
- [SmolLM2-135M-Instruct 权重](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [llama-bench](https://github.com/ggml-org/llama.cpp/tree/401563f10ec60754e688cd3165c1343cf4be9642/tools/llama-bench)
- [llama-batched-bench](https://github.com/ggml-org/llama.cpp/tree/401563f10ec60754e688cd3165c1343cf4be9642/tools/batched-bench)
