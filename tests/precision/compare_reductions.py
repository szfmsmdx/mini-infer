"""Compare matmul and reductions with FP64 and same-device PyTorch references."""

import argparse
import json
from pathlib import Path
import subprocess

import torch

from compare_torch import decode
from precision_gate import evaluate


CASES = ("matmul", "matmul_transpose", "sum_all", "sum_last", "mean_all", "mean_last",
         "softmax_first", "softmax_last")


def reference(case, name, dtype, device, *, fp64=False):
    def value(key):
        tensor = decode(case[key], dtype, device)
        return tensor.double() if fp64 else tensor

    op, _, mode = name.partition("_")
    if op == "matmul":
        a = value("a").requires_grad_(True)
        b = value("b").requires_grad_(True)
        y = a @ (b.T if mode == "transpose" else b)
        y.backward(value("g"))
        return {"forward": y.detach().cpu(), "grad_a": a.grad.cpu(), "grad_b": b.grad.cpu()}

    x = value("x").requires_grad_(True)
    if op == "softmax":
        y = x.softmax(0 if mode == "first" else 1)
    else:
        y = getattr(torch, op)(x, dim=None if mode == "all" else 1)
    y.backward(value("g"))
    return {"forward": y.detach().cpu(), "backward": x.grad.cpu()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    samples = args.report_dir / "samples.json"
    report_path = args.report_dir / "report.json"
    report_path.unlink(missing_ok=True)
    samples.unlink(missing_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("SKIP: PyTorch CUDA device unavailable")
        return 77
    process = subprocess.run([str(args.executable.resolve()), str(samples.resolve()), args.device])
    if process.returncode:
        return process.returncode
    data = json.loads(samples.read_text(encoding="utf-8"))
    if data["device"] != args.device:
        raise ValueError(f"expected {args.device} samples, got {data['device']}")

    groups = []
    for dtype in ("float32", "float16", "bfloat16"):
        for name in CASES:
            op = name.partition("_")[0]
            case = data[dtype][name]
            mathematical = reference(case, name, dtype, "cpu", fp64=True)
            baseline = reference(case, name, dtype, args.device)
            for stage, target in mathematical.items():
                actual = decode(case[stage], dtype)
                result = evaluate(op, stage, actual, target, baseline[stage], dtype)
                result.update(op=op, dtype=dtype, case=name, stage=stage)
                groups.append(result)
                if not result["accepted"]:
                    print(f"FAIL: {dtype} {name}.{stage}: {result}")

    report = {"device": args.device, "torch": torch.__version__, "groups": groups,
              "comparisons": sum(g["count"] for g in groups),
              "accepted": all(g["accepted"] for g in groups)}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(groups)} groups, accepted={report['accepted']}; report={report_path}")
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
