"""Check paged operators against dense FP64 formulas and same-device PyTorch."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

from precision_gate import PAGED_TOLERANCE, evaluate


CASES = {
    "packed_rope": ("packed_rope", "float32"),
    "split_rope": ("packed_rope", "float32"),
    "packed_rope_bf16": ("packed_rope", "bfloat16"),
    "split_rope_bf16": ("packed_rope", "bfloat16"),
    "paged_attention": ("paged_causal_attention", "float32"),
    "paged_gqa": ("paged_causal_attention", "float32"),
    "paged_gqa_fp16": ("paged_causal_attention", "float16"),
    "paged_gqa_bf16": ("paged_causal_attention", "bfloat16"),
    "paged_gqa_native_fp16": ("paged_causal_attention", "float16"),
    "paged_gqa_native_bf16": ("paged_causal_attention", "bfloat16"),
    "paged_gpt": ("paged_gpt", "float32"),
}


def matrix(values, channels, dtype=torch.float64, device="cpu"):
    return torch.tensor(values, dtype=dtype, device=device).reshape(-1, channels)


def rotate_heads(x, heads, position, interleaved=True):
    rows, channels = x.shape
    head_width = channels // heads
    # Keep positions and trigonometry in at least FP32 for the BF16 reference.
    work = x.float() if x.dtype == torch.bfloat16 else x
    frequencies = 10000 ** (-torch.arange(0, head_width, 2, dtype=work.dtype, device=x.device) / head_width)
    angles = torch.arange(position, position + rows, dtype=work.dtype, device=x.device)[:, None, None] * frequencies
    values = work.reshape(rows, heads, head_width)
    even, odd = (values[..., ::2], values[..., 1::2]) if interleaved else values.chunk(2, dim=-1)
    rotated = (even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos())
    output = torch.stack(rotated, dim=-1) if interleaved else torch.cat(rotated, dim=-1)
    return output.reshape(rows, channels).to(x.dtype)


def rope_reference(case, heads, channels, dtype=torch.float64, device="cpu"):
    x = matrix(case["input"], channels, dtype, device).requires_grad_(True)
    offsets = case["offsets"]
    output = torch.cat([rotate_heads(x[start:end], heads, position, case["interleaved"])
                        for start, end, position in zip(offsets[:-1], offsets[1:], case["positions"], strict=True)])
    output.backward(matrix(case["upstream"], channels, dtype, device))
    return {"output": output.detach(), "dx": x.grad}


def attention_reference(case, dtype=torch.float64, device="cpu"):
    heads, kv_heads, head_width = case["heads"], case["kv_heads"], case["head_dim"]
    channels, kv_dim = heads * head_width, kv_heads * head_width
    q = matrix(case["q"], channels, dtype, device).requires_grad_(True)
    k, v = (matrix(case[name], kv_dim, dtype, device).requires_grad_(True) for name in ("k", "v"))
    # Match the physical page dtype in SDPA and use double for the dense reference.
    cache_dtype = torch.float64 if dtype == torch.float64 else getattr(torch, case["kv_cache_dtype"])
    prefix_k = matrix(case["prefix_k"], kv_dim, cache_dtype, device)
    prefix_v = matrix(case["prefix_v"], kv_dim, cache_dtype, device)
    if "prefix_repeats" in case:
        prefix_k = prefix_k.repeat(case["prefix_repeats"], 1)
        prefix_v = prefix_v.repeat(case["prefix_repeats"], 1)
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
        visible = torch.arange(keys.shape[1], device=device) <= torch.arange(
            history, history + end - start, device=device)[:, None]
        if dtype == torch.float64:
            scores = queries @ keys.transpose(-2, -1) / head_width ** 0.5
            weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
            result = weights @ values
        else:
            # Concatenating FP32 history can promote the current K/V. SDPA requires matching Q.
            result = F.scaled_dot_product_attention(queries.to(keys.dtype), keys, values, attn_mask=visible)
        pieces.append(result.transpose(0, 1).reshape(-1, channels).to(dtype))
    output = torch.cat(pieces)
    if case.get("forward_only"):
        return {"output": output.detach()}
    output.backward(matrix(case["upstream"], channels, dtype, device))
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

    rtol, atol = PAGED_TOLERANCE
    report = {"device": args.device, "torch": torch.__version__, "atol": atol, "rtol": rtol, "checks": {}}
    cases = CASES.copy()
    if args.device == "cuda":
        cases["split_kv"] = ("paged_causal_attention", "float32")
        cases["split_kv_fp16"] = ("paged_causal_attention", "float16")
        cases["split_kv_bf16"] = ("paged_causal_attention", "bfloat16")
        cases["split_kv_native_fp16"] = ("paged_causal_attention", "float16")
        cases["split_kv_native_bf16"] = ("paged_causal_attention", "bfloat16")
        cases["split_kv_capacity"] = ("paged_causal_attention", "float32")
        cases["split_kv_over_capacity"] = ("paged_causal_attention", "float32")
    for name, (op, dtype_name) in cases.items():
        case = data[name]
        if case["dtype"] != dtype_name:
            raise ValueError(f"{name}: expected {dtype_name}, got {case['dtype']}")
        dtype = getattr(torch, dtype_name)
        if op == "packed_rope":
            if case["interleaved"] != name.startswith("packed_"):
                raise ValueError(f"{name}: unexpected RoPE layout")
            expected = rope_reference(case, data["heads"], data["channels"])
            baseline = rope_reference(case, data["heads"], data["channels"], dtype, args.device)
        elif op == "paged_causal_attention":
            expected = attention_reference(case)
            baseline = attention_reference(case, dtype, args.device)
        else:
            expected = gpt_reference(case, data["heads"], data["channels"])
            baseline = None
        case_rtol = rtol if dtype == torch.float32 else rtol + torch.finfo(dtype).eps / 2
        for stage, target in expected.items():
            exported = matrix(case[stage], target.shape[-1])
            if exported.shape != target.shape:
                raise ValueError(f"{name}.{stage}: output shape mismatch")
            gate_stage = "kv" if op == "paged_gpt" and stage != "logits" else stage
            torch_result = baseline[stage].detach().cpu() if baseline is not None else None
            gate = evaluate(op, gate_stage, exported.to(dtype), target, torch_result, dtype_name)

            # Preserve the original pointwise regression against the unrounded FP64 target.
            close = torch.isclose(exported, target, atol=atol, rtol=case_rtol)
            failed = (~close).flatten().nonzero().flatten().tolist()
            maximum = (exported - target).abs().max().item()
            accepted = gate["accepted"] and not failed
            report["checks"][f"{name}.{stage}"] = {
                "dtype": dtype_name, "values": exported.numel(), "max_abs_error": maximum,
                "rtol": case_rtol, "pointwise_failed_indices": failed, "gate": gate, "accepted": accepted,
            }
            print(f"{name}.{stage}: {'PASS' if accepted else 'FAIL'} "
                  f"max_abs_error={maximum:.3g} pointwise_failed={len(failed)} gate={gate['accepted']}")
    report["accepted"] = all(check["accepted"] for check in report["checks"].values())
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
