"""Compare paged operators and GPT inference with dense PyTorch FP64 references."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F


def matrix(values, channels):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, channels)


def rotate_heads(x, heads, position, interleaved=True):
    rows, channels = x.shape
    head_width = channels // heads
    frequencies = 10000 ** (-torch.arange(0, head_width, 2, dtype=x.dtype) / head_width)
    angles = torch.arange(position, position + rows, dtype=x.dtype)[:, None, None] * frequencies
    values = x.reshape(rows, heads, head_width)
    even, odd = (values[..., ::2], values[..., 1::2]) if interleaved else values.chunk(2, dim=-1)
    rotated = (even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos())
    return (torch.stack(rotated, dim=-1) if interleaved else torch.cat(rotated, dim=-1)).reshape(rows, channels)


def rope_reference(case, heads, channels):
    x = matrix(case["input"], channels).requires_grad_(True)
    offsets = case["offsets"]
    output = torch.cat([rotate_heads(x[start:end], heads, position, case["interleaved"])
                        for start, end, position in zip(offsets[:-1], offsets[1:], case["positions"], strict=True)])
    output.backward(matrix(case["upstream"], channels))
    return {"output": output.detach(), "dx": x.grad}


def attention_reference(case):
    heads, kv_heads, head_width = case["heads"], case["kv_heads"], case["head_dim"]
    channels, kv_dim = heads * head_width, kv_heads * head_width
    q = matrix(case["q"], channels).requires_grad_(True)
    k, v = (matrix(case[name], kv_dim).requires_grad_(True) for name in ("k", "v"))
    prefix_k = matrix(case["prefix_k"], kv_dim)
    prefix_v = matrix(case["prefix_v"], kv_dim)
    pieces = []
    offsets = case["offsets"]
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        keys, values = k[start:end], v[start:end]
        history = 0
        if i == 0:
            keys, values = torch.cat((prefix_k, keys)), torch.cat((prefix_v, values))
            history = len(prefix_k)
        queries = q[start:end].reshape(-1, heads, head_width).transpose(0, 1)
        keys = keys.reshape(-1, kv_heads, head_width).repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        values = values.reshape(-1, kv_heads, head_width).repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        scores = queries @ keys.transpose(-2, -1) / head_width ** 0.5
        visible = torch.arange(keys.shape[1]) <= torch.arange(history, history + end - start)[:, None]
        weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        pieces.append((weights @ values).transpose(0, 1).reshape(-1, channels))
    output = torch.cat(pieces)
    output.backward(matrix(case["upstream"], channels))
    return {"output": output.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}


def gpt_reference(case, heads, channels):
    weights = {name: torch.tensor(param["values"], dtype=torch.float64).reshape(param["shape"])
               for name, param in case["weights"].items()}
    embedding = weights["token_embedding.weight"]
    x = embedding[case["ids"]]
    expected = {}

    def norm(x, weight):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight

    def split_heads(x):
        return x.reshape(len(x), heads, channels // heads).transpose(0, 1)

    for layer in range(case["layers"]):
        prefix = f"decoder_{layer}."
        attn_input = norm(x, weights[prefix + "attention_norm.weight"])
        q = rotate_heads(F.linear(attn_input, weights[prefix + "q.weight"]), heads, 0)
        k = rotate_heads(F.linear(attn_input, weights[prefix + "k.weight"]), heads, 0)
        v = F.linear(attn_input, weights[prefix + "v.weight"])
        expected[f"k_{layer}"], expected[f"v_{layer}"] = k, v
        attn = F.scaled_dot_product_attention(split_heads(q), split_heads(k), split_heads(v), is_causal=True)
        x = x + F.linear(attn.transpose(0, 1).reshape(-1, channels), weights[prefix + "attention_projection.weight"])
        expanded = F.linear(norm(x, weights[prefix + "mlp_norm.weight"]), weights[prefix + "expand.weight"])
        x = x + F.linear(F.silu(expanded), weights[prefix + "contract.weight"])
    expected["logits"] = F.linear(norm(x, weights["final_norm.weight"]), embedding)
    return expected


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
    for name in ("packed_rope", "split_rope", "paged_attention", "paged_gqa", "paged_gqa_fp16", "paged_gqa_bf16", "paged_gpt"):
        case = data[name]
        if name == "paged_gpt":
            expected = gpt_reference(case, data["heads"], data["channels"])
        elif name in ("packed_rope", "split_rope"):
            expected = rope_reference(case, data["heads"], data["channels"])
        else:
            expected = attention_reference(case)
        case_rtol = rtol
        if case.get("dtype") in ("float16", "bfloat16"):
            case_rtol += torch.finfo(getattr(torch, case["dtype"])).eps / 2
        for stage, target in expected.items():
            actual = matrix(case[stage], target.shape[-1])
            torch.testing.assert_close(actual, target, atol=atol, rtol=case_rtol, msg=f"{name}.{stage}")
            maximum = (actual - target).abs().max().item()
            report["checks"][f"{name}.{stage}"] = {"max_abs_error": maximum, "values": actual.numel(), "rtol": case_rtol}
            print(f"{name}.{stage}: max_abs_error={maximum:.3g}")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
