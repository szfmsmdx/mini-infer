"""Compare mini-infer latency and fixed batches against llama.cpp (requires PyYAML).

    python benchmarks/compare.py --config examples/smollm.yaml --bin-dir build/benchmarks

The ratio is mini-infer / llama.cpp in tokens/s. With output.output_dir set,
both programs' JSONL records are kept beside the comparison.
"""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

try:
    import yaml
except ImportError:
    sys.exit("compare.py requires PyYAML: python -m pip install pyyaml")


def read_yaml(path):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def llama_options(main, config_dir):
    options = main["compare"]["llama_cpp"]
    model = (config_dir / options["model_path"]).resolve()
    if not model.is_file():
        raise ValueError(f"compare.llama_cpp.model_path: GGUF file not found: {model}")
    device = main["setting"].get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("setting.device must be cpu or cuda")
    layers = options["n_gpu_layers"] if device == "cuda" else 0
    if device == "cuda" and (type(layers) is not int or layers <= 0):
        raise ValueError("CUDA comparison requires a positive integer n_gpu_layers")
    for key in ("batch_size", "ubatch_size"):
        if type(options[key]) is not int or options[key] <= 0:
            raise ValueError(f"compare.llama_cpp.{key} must be a positive integer")
    k, v = options["cache_type_k"], options["cache_type_v"]
    return ["-m", str(model), "-dev", "CUDA0" if device == "cuda" else "none",
            "-ngl", str(layers), "-ctk", k, "-ctv", v,
            "-b", str(options["batch_size"]), "-ub", str(options["ubatch_size"])]


def numbers(values):
    return ",".join(map(str, values))


def latency_plan(bench):
    spec = bench["latency"]
    prefill, decode = spec.get("prefill", []), spec.get("decode", [])
    depths = spec.get("context_depth", [0])
    # Explicit zeros suppress llama-bench's default standalone tests for e2e-only runs.
    args = ["-o", "jsonl", "-r", str(bench.get("repeat", 5)), "-d", numbers(depths),
            "-p", numbers(prefill) or "0", "-n", numbers(decode) or "0"]
    if bench.get("warmup", 1) == 0:
        args.append("--no-warmup")
    pairs = [(p, 0) for p in prefill] + [(0, d) for d in decode]
    for p, d in spec.get("e2e", []):
        args.extend(["-pg", f"{p},{d}"])
        pairs.append((p, d))
    return args, [(p, d, depth) for depth in depths for p, d in pairs]


def fixed_plan(bench):
    spec = bench["throughput"]["fixed"]
    prefill, decode, batch = spec["prefill"], spec["decode"], spec["batch_size"]
    # Reserve one sequence per slot and allow the upstream 16-token warmup.
    capacity = max(batch) * max(16, max(prefill) + max(decode))
    args = ["--output-format", "jsonl", "-c", str(capacity),
            "-npp", numbers(prefill), "-ntg", numbers(decode), "-npl", numbers(batch)]
    return args, list(itertools.product(prefill, decode, batch))


def run(command):
    name = Path(command[0]).name
    # batched-bench logs the entire GGUF metadata on every run.
    logs = subprocess.PIPE if name.startswith("llama-") else None
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=logs)
    if result.returncode:
        if result.stderr:
            print(result.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        raise ValueError(f"{name} failed (exit {result.returncode})")
    rows = []
    for line_no, line in enumerate(result.stdout.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}: invalid JSONL at line {line_no}: {line[:120]}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{name}: expected a JSON object at line {line_no}")
        rows.append(row)
    return rows


def index_rows(rows, expected, mode, name):
    fields = ("n_prompt", "n_gen", "n_depth") if mode == "latency" else ("pp", "tg", "pl")
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"{name}: duplicate case {key}")
        if mode == "fixed" and row.get("is_pp_shared", False):
            raise ValueError(f"{name}: shared prompts are not comparable for {key}")
        result[key] = row
    missing = set(expected) - result.keys()
    extra = result.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"{name}: {fields} missing={sorted(missing)}, unexpected={sorted(extra)}")
    return result


def rate(row, field):
    value = row[field]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def compare(mode, expected, mini, llama):
    for key in expected:
        p, d, third = key
        if mode == "latency":
            depth, batch = third, 1
            metrics = [("e2e" if p and d else "prefill" if p else "decode", "avg_ts")]
        else:
            depth, batch = 0, third
            metrics = [("prefill", "speed_pp"), ("decode", "speed_tg"), ("e2e", "speed")]
        for metric, field in metrics:
            ours = rate(mini[key], field)
            baseline = statistics.mean(rate(run[key], field) for run in llama)
            yield {"mode": mode, "prefill": p, "decode": d, "depth": depth, "batch_size": batch,
                   "metric": metric, "mini_ts": ours, "llama_ts": baseline, "ratio": ours / baseline}


def jsonl(rows):
    return "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)


def report(rows, fmt):
    if fmt == "json":
        return json.dumps(rows, indent=2, allow_nan=False) + "\n"
    if fmt == "jsonl":
        return jsonl(rows)
    return (
        f"KV (K/V): mini-infer {rows[0]['mini_kv']}, llama.cpp {rows[0]['llama_kv']}\n\n"
        "| mode    | prefill | decode | depth | B | metric  | mini t/s | llama t/s | mini/llama |\n"
        "|---------|--------:|-------:|------:|--:|---------|---------:|----------:|-----------:|\n"
        + "".join(f"| {r['mode']:7} | {r['prefill']:7} | {r['decode']:6} | {r['depth']:5} "
                  f"| {r['batch_size']} | {r['metric']:7} | {r['mini_ts']:8.2f} "
                  f"| {r['llama_ts']:9.2f} | {r['ratio']:10.3f} |\n" for r in rows)
    )


def benchmark(args):
    config = args.config.resolve()
    main = read_yaml(config)
    path = (config.parent / main["benchmark"]).resolve()
    bench = read_yaml(path)
    settings = bench.get("output", {})
    if not isinstance(settings, dict):
        raise ValueError("output must be a YAML mapping")
    dest = path.parent / settings["output_dir"] if "output_dir" in settings else None
    fmt = args.output or settings.get("format", "md")
    if fmt not in ("md", "json", "jsonl"):
        raise ValueError("output.format must be md, json or jsonl")
    repeat = bench.get("repeat", 5)
    if type(repeat) is not int or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    common = llama_options(main, config.parent)
    llama = main["compare"]["llama_cpp"]
    modes = [args.mode]
    if args.mode == "all":
        modes = []
        if "latency" in bench:
            modes.append("latency")
        if "fixed" in bench.get("throughput", {}):
            modes.append("fixed")
        if not modes:
            raise ValueError("No comparable workload: configure latency or throughput.fixed")
    if "latency" in modes and "f32" in (llama["cache_type_k"], llama["cache_type_v"]):
        raise ValueError("The pinned llama-bench does not accept f32 KV; use f16 for llama.cpp")
    kv = f"{llama['cache_type_k']}/{llama['cache_type_v']}"
    if bench.get("warmup", 1) > 1 or ("fixed" in modes and bench.get("warmup", 1) == 0):
        print("Warning: llama-bench supports 0 or 1 warmup; batched-bench always warms up once.",
              file=sys.stderr)

    def exe(name):
        binary = args.bin_dir / (name + ".exe" if os.name == "nt" else name)
        if not binary.is_file():
            raise ValueError(f"missing executable: {binary} (check --bin-dir and BUILD_LLAMA_BENCHMARKS)")
        return str(binary.resolve())

    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    rows = []
    precisions = set()
    for mode in modes:
        mini_args = ["--config", str(config), "--output", "jsonl"]
        if mode == "latency":
            mini = [exe("latency"), *mini_args]
            extra, cases = latency_plan(bench)
            reference = [exe("llama-bench"), *common, *extra]
            rounds = 1  # llama-bench handles -r internally.
        else:
            mini = [exe("throughput"), *mini_args, "--mode", "fixed"]
            extra, cases = fixed_plan(bench)
            reference = [exe("llama-batched-bench"), *common, *extra]
            rounds = repeat  # batched-bench has one sample per case per invocation.
        if not cases or len(set(cases)) != len(cases):
            raise ValueError(f"{mode}: empty or duplicate benchmark cases")

        mini_rows = index_rows(run(mini), cases, mode, "mini-infer")
        precisions.update(f"{item['type_k']}/{item['type_v']}" for item in mini_rows.values())
        if len(precisions) != 1:
            raise ValueError("mini-infer KV precision changed during comparison")
        mini_kv, = precisions
        if not rows and mini_kv != kv:
            print(f"Warning: different KV precision (K/V): mini-infer {mini_kv}, llama.cpp {kv}.",
                  file=sys.stderr)
        llama_runs = [index_rows(run(reference), cases, mode, f"llama.cpp run {i}")
                      for i in range(1, rounds + 1)]
        rows.extend(compare(mode, cases, mini_rows, llama_runs))
        if dest:
            raw = jsonl(row for result in llama_runs for row in result.values())
            (dest / f"compare-{mode}-llama.jsonl").write_text(raw, encoding="utf-8")

    for row in rows:
        row.update(mini_kv=mini_kv, llama_kv=kv)
    text = report(rows, fmt)
    if dest:
        (dest / f"compare.{fmt}").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="main model YAML")
    parser.add_argument("--bin-dir", type=Path, default=Path("build/benchmarks"),
                        help="directory containing mini-infer and llama.cpp benchmark executables")
    parser.add_argument("--mode", choices=["all", "latency", "fixed"], default="all")
    parser.add_argument("--output", choices=["md", "json", "jsonl"], help="override output.format")
    try:
        benchmark(parser.parse_args())
    except KeyError as exc:
        parser.error(f"missing configuration or result field: {exc}")
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
