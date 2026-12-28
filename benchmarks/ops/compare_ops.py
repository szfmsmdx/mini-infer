"""Compare two operator benchmark CSVs: old / new mini-infer median.

    python benchmarks/ops/compare_ops.py old.csv new.csv > speedup.csv

A speedup above 1 means the new run was faster. Unsupported rows have no speedup.
"""

import argparse
import csv
import math
from pathlib import Path
import re
import sys


OP_KEY = ("op", "rows", "cols", "dtype")
MATMUL_KEY = ("m", "k", "n", "layout", "dtype", "output_dtype")
COMMON = {"backend", "scope", "includes", "dtype"}
THREADS = {"mini_threads", "ggml_threads"}
ACTIVATION = {"mini_threads", "gate_inputs", "calls_per_sample"}
SETTINGS = COMMON | THREADS | ACTIVATION | {
    "device", "ggml_AVX2", "ggml_FMA", "compiler", "config", "threads_scope", "output_dtype",
    "ggml_revision", "warmups", "samples", "alternating_order", "seed",
}


def read_run(path):
    settings, lines = {}, []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("#"):
            if line.strip():
                lines.append(line)
            continue
        # Keep spaces in GPU names and scope descriptions; ignore mini_revision.
        for field in re.split(r"\s+(?=\w+=)", line[1:].strip()):
            name, _, value = field.partition("=")
            if name in SETTINGS:
                if name in settings:
                    raise ValueError(f"{path}: duplicate setting {name}")
                settings[name] = value
    if settings.get("scope") == "cpu_activation":
        required = COMMON | ACTIVATION
    else:
        required = COMMON | ({"device"} if "device" in settings else THREADS)
    if settings.get("scope") == "cpu_matmul":
        required.add("output_dtype")
    missing = [key for key in sorted(required) if not settings.get(key)]
    if missing:
        raise ValueError(f"{path}: missing metadata: {', '.join(missing)}")

    reader = csv.DictReader(lines)
    fields = reader.fieldnames or []
    matmul = settings["scope"] == "cpu_matmul"
    columns = set(MATMUL_KEY if matmul else OP_KEY) | {"mini_median_ms", "status"}
    if not columns.issubset(fields) or len(set(fields)) != len(fields):
        raise ValueError(f"{path}: missing or duplicate CSV columns")
    cases = {}
    for row in reader:
        if None in row or not all(row[key] for key in columns - {"mini_median_ms"}):
            raise ValueError(f"{path}: incomplete or malformed row {reader.line_num}")
        if matmul:
            shape = int(row["m"]), int(row["k"]), int(row["n"])
            key = (*shape, row["layout"], row["dtype"], row["output_dtype"])
            if row["output_dtype"] != settings["output_dtype"] or row["layout"] not in {"weight.T", "row-major"}:
                raise ValueError(f"{path}: invalid layout or inconsistent output dtype for {key}")
        else:
            shape = int(row["rows"]), int(row["cols"])
            key = (row["op"], *shape, row["dtype"])
        if min(shape) <= 0 or row["dtype"] != settings["dtype"]:
            raise ValueError(f"{path}: invalid shape or inconsistent dtype for {key}")
        if key in cases:
            raise ValueError(f"{path}: duplicate case {key}")
        if row["status"] == "unsupported_ggml":
            cases[key] = None
        elif row["status"] == "pass":
            median = float(row["mini_median_ms"] or "nan")
            if not math.isfinite(median) or median <= 0:
                raise ValueError(f"{path}: invalid mini_median_ms for {key}")
            cases[key] = median
        else:
            raise ValueError(f"{path}: unexpected status {row['status']!r} for {key}")
    if not cases:
        raise ValueError(f"{path}: no benchmark cases")
    return settings, cases


def compare(old_path, new_path):
    old_settings, old = read_run(old_path)
    new_settings, new = read_run(new_path)
    for key in sorted(old_settings.keys() | new_settings.keys()):
        if old_settings.get(key) != new_settings.get(key):
            raise ValueError(f"{key} differs: {old_settings.get(key)!r} vs {new_settings.get(key)!r}")
    if old.keys() != new.keys():
        raise ValueError(f"cases differ: only old={sorted(old.keys() - new.keys())}, "
                         f"only new={sorted(new.keys() - old.keys())}")
    if not any(old[key] and new[key] for key in old):
        raise ValueError("no comparable cases: all unsupported by ggml in at least one run")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = MATMUL_KEY if old_settings["scope"] == "cpu_matmul" else OP_KEY
    writer.writerow([*fields, "old_median_ms", "new_median_ms", "speedup", "status"])
    for key, before in old.items():
        after = new[key]
        if before is None or after is None:
            writer.writerow([*key, before, after, "", "unsupported_ggml"])
        else:
            writer.writerow([*key, before, after, f"{before / after:.6f}", "pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    try:
        compare(args.old, args.new)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
