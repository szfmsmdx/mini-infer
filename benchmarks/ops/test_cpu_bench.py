"""Exercise the CPU benchmark CLIs and compare their measured CSVs."""

import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def run(*args, success=True):
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="3", OMP_DYNAMIC="FALSE")
    result = subprocess.run(args, env=env, capture_output=True, encoding="utf-8")
    assert (result.returncode == 0) == success, (args, result.stderr, result.stdout)
    return result.stdout


def parse(text):
    return list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))


def check(matmul, ops, openmp, activation):
    threads = "3" if openmp == "1" else "1"
    common = ["--threads", threads, "--samples", "3", "--warmups", "1"]
    shape = ["--m", "9", "--k", "131", "--n", "193"]
    args = [matmul, *common, "--output", "csv", "--dtype", "bf16", *shape]
    text = run(*args, "--output-dtype", "same")
    assert f"mini_threads={threads} ggml_threads={threads} threads_scope=budget" in text
    rows = parse(text)
    assert [row["layout"] for row in rows] == ["row-major", "weight.T"]
    for row in rows:
        assert row["dtype"] == row["output_dtype"] == "bfloat16"
        assert row["status"] == "pass" and float(row["mini_median_ms"]) > 0
        assert int(row["flops"]) == 2 * 9 * 131 * 193
        assert int(row["bytes"]) == 2 * (9 * 131 + 131 * 193 + 9 * 193)

    packed = [matmul, *common, "--output", "csv", "--dtype", "bf16", "--output-dtype", "same",
              "--weight-packing", "on", "--m", "9", "--k", "64", "--n", "32"]
    report = run(*packed)
    plain, projection = parse(report)
    assert int(plain["packed_weight_bytes"]) == 0
    expected_bytes = 2 * 64 * 32 if "mini_AVX2=1" in report else 0
    assert int(projection["packed_weight_bytes"]) == expected_bytes
    assert float(projection["weight_pack_ms"]) >= 0 and projection["status"] == "pass"
    run(matmul, "--weight-packing", "invalid", success=False)

    for dtype in ("f32", "f16", "bf16"):
        row, = parse(run(matmul, *common, "--output", "csv", "--dtype", dtype, "--layout", "weight.T",
                         "--m", "129", "--k", "97", "--n", "2"))
        assert row["output_dtype"] == "float32" and row["status"] == "pass"
        width = 4 if dtype == "f32" else 2
        assert int(row["bytes"]) == width * (129 * 97 + 97 * 2) + 4 * 129 * 2

    forward = run(ops, *common, "--op", "rmsnorm", "--rows", "9", "--cols", "1024")
    assert f"mini_threads={threads} ggml_threads={threads} threads_scope=budget" in forward
    assert parse(forward)[0]["status"] == "pass"
    fixed = run(activation, *common, "--rows", "1", "--cols", "576")
    rotating = run(activation, *common, "--rows", "1", "--cols", "576", "--inputs", "128")
    for output in (fixed, rotating):
        rows = parse(output)
        assert [row["op"] for row in rows] == ["silu", "swiglu"]
        for row in rows:
            assert row["dtype"] == "bfloat16" and row["status"] == "pass"
            assert float(row["mini_median_ms"]) > 0
    for op, count in (("swiglu", "1"), ("silu", "9")):
        row, = parse(run(activation, *common, "--rows", count, "--cols", "1536", "--op", op))
        assert (row["op"], row["rows"], row["cols"], row["status"]) == (op, count, "1536", "pass")
    run(activation, "--inputs", "0", success=False)
    run(ops, *common, "--ggml-threads", "1", success=False)
    run(matmul, "--threads", "0", success=False)
    run(matmul, "--n", "-1", success=False)
    if openmp == "0":
        run(matmul, "--threads", "2", success=False)

    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
        compare = [sys.executable, Path(__file__).with_name("compare_ops.py"), a, b]
        for output in (forward, text, fixed, rotating):
            a.write_text(output, encoding="utf-8")
            b.write_text(output, encoding="utf-8")
            assert all(float(row["speedup"]) == 1 for row in parse(run(*compare)))
        b.write_text(fixed, encoding="utf-8")
        assert "gate_inputs" in subprocess.run(compare, capture_output=True, encoding="utf-8").stderr
        a.write_text(text, encoding="utf-8")
        b.write_text(run(*args), encoding="utf-8")
        assert "output_dtype" in subprocess.run(compare, capture_output=True, encoding="utf-8").stderr
        b.write_text(text.replace("9,131,193,", "9,131,194,"), encoding="utf-8")
        run(*compare, success=False)


if __name__ == "__main__":
    check(*sys.argv[1:])
