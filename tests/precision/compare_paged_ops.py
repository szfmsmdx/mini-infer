"""Compare FP32 paged operators with independent PyTorch FP64 references."""

import argparse
import json
from pathlib import Path
import subprocess

import torch


def matrix(values, channels):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, channels)


def rope_reference(case, heads, channels):
    x = matrix(case["input"], channels).requires_grad_(True)
    head_width = channels // heads
    frequencies = 10000 ** (-torch.arange(0, head_width, 2, dtype=x.dtype) / head_width)
    pieces = []
    offsets = case["offsets"]
    for start, end, position in zip(offsets[:-1], offsets[1:], case["positions"], strict=True):
        pairs = x[start:end].reshape(end - start, heads, head_width // 2, 2)
        angles = torch.arange(position, position + end - start, dtype=x.dtype)[:, None, None] * frequencies
        even, odd = pairs.unbind(-1)
        rotated = torch.stack((even * angles.cos() - odd * angles.sin(),
                               even * angles.sin() + odd * angles.cos()), dim=-1)
        pieces.append(rotated.reshape(-1, channels))
    output = torch.cat(pieces)
    output.backward(matrix(case["upstream"], channels))
    return {"output": output.detach(), "dx": x.grad}


def attention_reference(case, heads, channels):
    q, k, v = (matrix(case[name], channels).requires_grad_(True) for name in ("q", "k", "v"))
    prefix_k = matrix(case["prefix_k"], channels)
    prefix_v = matrix(case["prefix_v"], channels)
    head_width = channels // heads
    pieces = []
    offsets = case["offsets"]
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        keys, values = k[start:end], v[start:end]
        history = 0
        if i == 0:
            keys, values = torch.cat((prefix_k, keys)), torch.cat((prefix_v, values))
            history = len(prefix_k)
        queries = q[start:end].reshape(-1, heads, head_width).transpose(0, 1)
        keys = keys.reshape(-1, heads, head_width).transpose(0, 1)
        values = values.reshape(-1, heads, head_width).transpose(0, 1)
        scores = queries @ keys.transpose(-2, -1) / head_width ** 0.5
        visible = torch.arange(keys.shape[1]) <= torch.arange(history, history + end - start)[:, None]
        weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        pieces.append((weights @ values).transpose(0, 1).reshape(-1, channels))
    output = torch.cat(pieces)
    output.backward(matrix(case["upstream"], channels))
    return {"output": output.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}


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
    process = subprocess.run([str(args.executable.resolve()), str(samples.resolve()), args.device])
    if process.returncode:
        return process.returncode
    data = json.loads(samples.read_text(encoding="utf-8"))
    if data["device"] != args.device:
        raise ValueError(f"expected {args.device} samples, got {data['device']}")

    atol, rtol = 2e-6, 2e-5
    report = {"device": args.device, "torch": torch.__version__, "atol": atol, "rtol": rtol, "checks": {}}
    for name, reference in (("packed_rope", rope_reference), ("paged_attention", attention_reference)):
        case = data[name]
        expected = reference(case, data["heads"], data["channels"])
        for stage, target in expected.items():
            actual = matrix(case[stage], data["channels"])
            torch.testing.assert_close(actual, target, atol=atol, rtol=rtol, msg=f"{name}.{stage}")
            maximum = (actual - target).abs().max().item()
            report["checks"][f"{name}.{stage}"] = {"max_abs_error": maximum, "values": actual.numel()}
            print(f"{name}.{stage}: max_abs_error={maximum:.3g}")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
