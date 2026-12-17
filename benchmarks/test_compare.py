"""Run with python benchmarks/test_compare.py; no model or GPU needed."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare


class CompareTest(unittest.TestCase):
    def test_cuda_comparison_rejects_cpu_offload_and_invalid_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights.gguf").touch()
            options = dict(model_path="weights.gguf", n_gpu_layers=99, batch_size=32,
                           ubatch_size=16, cache_type_k="f16", cache_type_v="f16")
            for field, value in (("n_gpu_layers", "0"), ("batch_size", 0), ("ubatch_size", -1)):
                main = {"setting": {"device": "cuda"}, "compare": {"llama_cpp": {**options, field: value}}}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    compare.llama_options(main, root)

    def test_latency_grid_and_e2e_only(self):
        bench = {"repeat": 3, "warmup": 0, "latency": {
            "prefill": [16, 32], "decode": [4], "context_depth": [0, 64],
            "e2e": [[16, 8], [32, 12]],
        }}
        args, cases = compare.latency_plan(bench)
        self.assertEqual(args, ["-o", "jsonl", "-r", "3", "-d", "0,64", "-p", "16,32", "-n", "4",
                                "--no-warmup", "-pg", "16,8", "-pg", "32,12"])
        self.assertEqual(len(cases), 10)
        self.assertIn((0, 4, 64), cases)
        self.assertIn((32, 12, 0), cases)
        args, cases = compare.latency_plan({"latency": {"e2e": [[16, 8]]}})
        self.assertEqual(args[-6:], ["-p", "0", "-n", "0", "-pg", "16,8"])
        self.assertEqual(cases, [(16, 8, 0)])

    def test_fixed_grid_and_average_by_case(self):
        spec = {"prefill": [64], "decode": [32], "batch_size": [1, 4]}
        args, cases = compare.fixed_plan({"throughput": {"fixed": spec}})
        self.assertEqual(args, ["--output-format", "jsonl", "-c", "384", "-npp", "64",
                                "-ntg", "32", "-npl", "1,4"])

        def row(batch, speed):
            return {"pp": 64, "tg": 32, "pl": batch, "speed_pp": speed * 2,
                    "speed_tg": speed / 2, "speed": speed, "is_pp_shared": 0}

        mini = [row(1, 10), row(4, 60)]
        llama = [[row(4, 90), row(1, 4)], [row(1, 6), row(4, 150)]]
        rows = list(compare.compare("fixed", cases, compare.index_rows(mini, cases, "fixed", "mini"),
                                    [compare.index_rows(r, cases, "fixed", "llama") for r in llama]))
        self.assertEqual([r["metric"] for r in rows], ["prefill", "decode", "e2e"] * 2)
        self.assertEqual([r["llama_ts"] for r in rows], [10, 2.5, 5, 240, 60, 120])
        self.assertEqual([r["ratio"] for r in rows], [2] * 3 + [0.5] * 3)
        with self.assertRaisesRegex(ValueError, "shared prompts"):
            compare.index_rows([{**mini[0], "is_pp_shared": 1}], cases, "fixed", "llama")

    def test_reject_missing_duplicate_or_invalid_results(self):
        cases = [(32, 0, 0)]
        row = {"n_prompt": 32, "n_gen": 0, "n_depth": 0, "avg_ts": 1}
        for bad in ([], [row, row], [{**row, "n_depth": 1}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare.index_rows(bad, cases, "latency", "llama")
        for value in (0, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare.rate({"avg_ts": value}, "avg_ts")

    def test_config_paths_commands_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "cases").mkdir()
            (root / "model.gguf").touch()
            config = root / "model.yaml"
            config.write_text("""
setting: {device: cpu}
benchmark: cases/test.yaml
compare:
  llama_cpp:
    model_path: model.gguf
    cache_type_k: f16
    cache_type_v: f16
    n_gpu_layers: 99
    batch_size: 128
    ubatch_size: 64
""", encoding="utf-8")
            (root / "cases/test.yaml").write_text("""
repeat: 2
output: {format: json, output_dir: results}
latency: {prefill: [32]}
throughput:
  fixed: {prefill: [32], decode: [8], batch_size: [2]}
""", encoding="utf-8")
            for name in ["latency", "throughput", "llama-bench", "llama-batched-bench"]:
                (root / (name + ".exe" if os.name == "nt" else name)).touch()

            lat = [{"n_prompt": 32, "n_gen": 0, "n_depth": 0, "avg_ts": 100}]
            fixed = [{"pp": 32, "tg": 8, "pl": 2, "speed_pp": 90, "speed_tg": 20, "speed": 80}]
            mini = {"type_k": "f32", "type_v": "f32"}
            args = argparse.Namespace(config=config, bin_dir=root, mode="all", output=None)
            out, err = StringIO(), StringIO()
            results = [[{**lat[0], **mini}], lat, [{**fixed[0], **mini}], fixed, fixed]
            with patch.object(compare, "run", side_effect=results) as runner:
                with redirect_stdout(out), redirect_stderr(err):
                    compare.benchmark(args)
            commands = [call.args[0] for call in runner.call_args_list]
            self.assertIn(str(root / "model.gguf"), commands[1])
            self.assertEqual(commands[1][commands[1].index("-ngl") + 1], "0")
            self.assertEqual(commands[2][-2:], ["--mode", "fixed"])
            self.assertEqual(commands[3], commands[4])
            self.assertIn("f32/f32", err.getvalue())
            folder = root / "cases/results"
            rows = json.loads(out.getvalue())
            self.assertEqual(rows, json.loads((folder / "compare.json").read_text(encoding="utf-8")))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["llama_kv"], "f16/f16")
            self.assertEqual(len((folder / "compare-fixed-llama.jsonl").read_text().splitlines()), 2)
            self.assertIn("mini/llama", compare.report(rows, "md"))
            self.assertEqual(list(map(json.loads, compare.report(rows, "jsonl").splitlines())), rows)


if __name__ == "__main__":
    unittest.main()
