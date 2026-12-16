"""Numerical contracts shared by the CPU and CUDA sample comparators."""

import torch


# Classify the output under test, not the kernel used to compute it.
TYPES = {
    "neg": {"forward": "A", "backward": "A"},
    "add": {"forward": "B", "grad_a": "A", "grad_b": "A"},
    "sub": {"forward": "B", "grad_a": "A", "grad_b": "A"},
    "mul": {"forward": "B", "grad_a": "B", "grad_b": "B"},
    "div": {"forward": "C", "grad_a": "C", "grad_b": "C"},
    "exp": {"forward": "C", "backward": "B"},
    "log": {"forward": "C", "backward": "C"},
    "sqrt": {"forward": "C", "backward": "C"},
    "rsqrt": {"forward": "C", "backward": "C"},
    "sigmoid": {"forward": "C", "backward": "C"},
    "silu": {"forward": "C", "backward": "C"},
    "sum": {"forward": "D", "backward": "A"},
    "mean": {"forward": "D", "backward": "C"},
    "softmax": {"forward": "D", "backward": "D"},
    "matmul": {"forward": "D", "grad_a": "D", "grad_b": "D"},
    "rms_norm": {"forward": "D", "grad_x": "D", "grad_weight": "D"},
    "packed_rope": {"output": "C", "dx": "C"},
    "paged_causal_attention": {"output": "D", "dq": "D", "dk": "D", "dv": "D"},
    "paged_gpt": {"logits": "D", "kv": "D"},
}
TOLERANCES = {
    "float32": (1.3e-6, 1e-5),
    "float16": (1e-3, 1e-5),
    "bfloat16": (1.6e-2, 1e-5),
}
TORCH_FACTOR = 2.0
# Fixed dense FP64 regression for the paged model, including its cache.
PAGED_TOLERANCE = (2e-5, 2e-6)
OVERRIDES = {
    ("paged_gpt", "float32", "kv"): PAGED_TOLERANCE,
    ("paged_gpt", "float32", "logits"): PAGED_TOLERANCE,
}


def _metrics(values, ref):
    error = (values - ref).abs()
    return {
        "max_abs_error": error.max().item(),
        "relative_rms": (error.square().mean().sqrt() / (ref.square().mean().sqrt() + 1e-8)).item(),
    }


def evaluate(op, stage, actual, mathematical, baseline, dtype):
    """Compare one output. A/B never borrow a tolerance from a model backend."""
    stage = "forward" if stage == "special" else stage
    kind = TYPES[op][stage]
    rtol, atol = OVERRIDES.get((op, dtype, stage), TOLERANCES[dtype])
    if (not actual.numel() or actual.dtype != getattr(torch, dtype)
            or mathematical.shape != actual.shape
            or mathematical.dtype not in (torch.float64, actual.dtype)
            or (baseline is not None and (baseline.shape != actual.shape or baseline.dtype != actual.dtype))):
        raise ValueError("empty tensor or inconsistent output shape/dtype")
    rounded = mathematical.to(actual.dtype).flatten()
    a = actual.flatten()
    # Nonfinite outputs must match the mathematical reference after conversion.
    finite = torch.isfinite(rounded) & torch.isfinite(a)
    matches = (a == rounded) | (torch.isnan(a) & torch.isnan(rounded))
    bad = ~finite & ~matches
    result = {"type": kind, "count": a.numel(), "nonfinite_failed": int(bad.sum()),
              "zero_mismatch": int((finite & ((a == 0) != (rounded == 0))).sum()),
              "zero_sign_mismatch": int(((a == 0) & (rounded == 0) &
                                         (torch.signbit(a) != torch.signbit(rounded))).sum())}
    ref = mathematical.flatten().double() if kind == "D" else rounded.double()
    values = a.double()
    error = (values - ref).abs()
    result["max_abs_error"] = error[finite].max().item() if finite.any() else None
    if kind == "A":
        raw = torch.int16 if a.element_size() == 2 else torch.int32
        bad = a.contiguous().view(raw) != rounded.contiguous().view(raw)
    elif kind == "B":
        bad |= finite & ~matches
    elif kind == "C":
        limit = atol + rtol * ref.abs()
        if baseline is not None:
            torch_error = (baseline.flatten().double() - ref).abs()
            # An overflow in Torch cannot authorize an arbitrary finite error.
            limit = torch.where(torch_error.isfinite(), torch.maximum(limit, TORCH_FACTOR * torch_error), limit)
        bad |= finite & (error > limit)
        result.update(rtol=rtol, atol=atol)
    elif kind == "D":
        # A reduction case tests a finite tensor, not just its finite subset.
        bad = ~finite
        result["nonfinite_failed"] = int(bad.sum())
        if not bad.any():
            metrics = _metrics(values, ref)
            limits = {"max_abs_error": atol + rtol * ref.abs().max().item(), "relative_rms": rtol}
            if baseline is not None and baseline.isfinite().all():
                torch_metrics = _metrics(baseline.flatten().double(), ref)
                result["torch_metrics"] = torch_metrics
                for name in limits:
                    limits[name] = max(limits[name], TORCH_FACTOR * torch_metrics[name])
            result.update(metrics, limits=limits, worst_index=int(error.argmax()))
            result["failed_metrics"] = [name for name in limits if metrics[name] > limits[name]]
    else:
        raise ValueError(f"unknown precision type: {kind}")
    indices = bad.nonzero().flatten().tolist()
    result.update(failed_indices=indices, accepted=not indices and not result.get("failed_metrics"))
    return result
