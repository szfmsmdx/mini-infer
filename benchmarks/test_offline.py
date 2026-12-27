"""Exercise both benchmark CLIs with a tiny, deterministic Llama checkpoint."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def checkpoint(path):
    config = dict(model_type="llama", vocab_size=32, max_position_embeddings=32, hidden_size=8,
                  num_attention_heads=2, num_hidden_layers=1, intermediate_size=16,
                  tie_word_embeddings=True, eos_token_id=0)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    shapes = {"model.embed_tokens.weight": [32, 8], "model.norm.weight": [8]}
    for proj in "qkvo":
        shapes[f"model.layers.0.self_attn.{proj}_proj.weight"] = [8, 8]
    for proj in ("gate", "up", "down"):
        shapes[f"model.layers.0.mlp.{proj}_proj.weight"] = [8, 16] if proj == "down" else [16, 8]
    for norm in ("input", "post_attention"):
        shapes[f"model.layers.0.{norm}_layernorm.weight"] = [8]
    header, offset = {}, 0
    for name, shape in shapes.items():
        end = offset + math.prod(shape) * 4
        header[name] = dict(shape=shape, dtype="F32", data_offsets=[offset, end])
        offset = end
    payload = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(payload)) + payload + bytes(offset))


def check(latency, throughput):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint(root)
        (root / "cases").mkdir()
        config = root / "model.yaml"
        config.write_text("""
model_spec: {base_model: {model_dir: .}}
setting:
  device: cpu
  max_seq_len: 32
  scheduler:
    max_batch_size: 2
    max_batched_tokens: 32
    chunk_size: 3  # continuous 分块，latency 和 fixed 仍须容纳整批 8-token prefill。
    block_manager: {block_size: 4, kv_cache_ratio: 0.0001}
benchmark: cases/workload.yaml
""", encoding="utf-8")
        workload = root / "cases" / "workload.yaml"
        workload.write_text("""
warmup: 1
repeat: 2
output: {output_dir: ../results, format: json}
latency:
  prefill: [8]
  decode: [3]
  e2e: [[8, 3], [30, 3]]
  context_depth: [0, 4]
throughput:
  fixed: {prefill: [8], decode: [3], batch_size: [1, 2]}
  continuous:
    num_requests: 5
    ignore_eos: true
    fixed: {input_length: 8, output_length: 3}
    random: {input_length: [5, 9], output_length: [2, 4]}
""", encoding="utf-8")

        def run(program, *args):
            return subprocess.run([program, "--config", config, *args], capture_output=True, encoding="utf-8")

        result = run(latency)
        assert result.returncode == 0 and "exceeds context" in result.stderr, result.stderr
        rows = json.loads(result.stdout)
        assert rows == json.loads((root / "results/latency.json").read_text(encoding="utf-8"))
        assert [(r["n_prompt"], r["n_gen"], r["n_depth"]) for r in rows] == [
            (p, d, depth) for depth in (0, 4) for p, d in [(8, 0), (0, 3), (8, 3)]]
        for row in rows:
            assert len(row["samples_ns"]) == len(row["samples_ts"]) == 2
            for ns, rate in zip(row["samples_ns"], row["samples_ts"]):
                assert math.isclose(ns * rate, (row["n_prompt"] + row["n_gen"]) * 1e9)
        result = run(throughput, "--output", "jsonl")
        assert result.returncode == 0, result.stderr
        single, pair, fixed, random = map(json.loads, result.stdout.splitlines())
        assert single["n_kv"] == 11 and pair["n_kv"] == 22
        assert math.isclose(pair["speed_tg"], sum(6e9 / t for t in pair["samples_tg_ns"]) / 2)
        assert fixed["input_tokens"] == [40, 40] and fixed["output_tokens"] == [15, 15]
        assert random["output_tokens"][0] == random["output_tokens"][1]
        assert 10 <= random["output_tokens"][0] <= 20
        result = run(throughput, "--mode", "continuous", "--output", "md")
        assert result.returncode == 0 and "req/s" in result.stdout and "N_KV" not in result.stdout
        workload.write_text("latency: {decode: [-1]}", encoding="utf-8")
        assert run(latency).returncode != 0


if __name__ == "__main__":
    check(*sys.argv[1:])
