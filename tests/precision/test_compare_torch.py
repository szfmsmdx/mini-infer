"""Checks for the oracle bridge itself, including deliberately wrong outputs."""

import copy
import math
import unittest

import torch

from compare_torch import (
    BINARY, TOLERANCES, UNARY, compare_record, decode, math_reference,
    reference, validate_inventory, cohort_ranges, accept_cohorts,
)
from precision_gate import evaluate


class ComparatorTest(unittest.TestCase):
    @staticmethod
    def record(name, a, g=None, b=None, dtype="float32"):
        record = {"name": name, "dtype": dtype, "device": "cpu"}
        for key, values in (("a", a), ("g", g), ("b", b)):
            if values is None:
                continue
            tensor = torch.tensor(values, dtype=torch.float64).to(getattr(torch, dtype))
            bits = tensor.view(torch.int32 if dtype == "float32" else torch.int16)
            mask = 0xffffffff if dtype == "float32" else 0xffff
            record[key] = {"shape": list(tensor.shape), "stride": list(tensor.stride()),
                           "offset": 0, "bits": [v & mask for v in bits.tolist()]}
        return record

    def test_type_a_preserves_bits_and_checks_each_gradient(self):
        for dtype in TOLERANCES:
            x = torch.tensor([0., 1.], dtype=getattr(torch, dtype))
            for op, stage in (("neg", "backward"), ("sum", "backward"), ("add", "grad_a")):
                result = evaluate(op, stage, x, torch.tensor([-0., 1.], dtype=x.dtype), x, dtype)
                self.assertEqual(result["type"], "A")
                self.assertEqual(result["failed_indices"], [0])

    def test_type_b_rejects_one_ulp_even_if_torch_agrees(self):
        for dtype in TOLERANCES:
            ref = torch.tensor([1.], dtype=getattr(torch, dtype))
            actual = ref + torch.finfo(ref.dtype).eps
            for op, stage in (("add", "forward"), ("mul", "grad_b")):
                result = evaluate(op, stage, actual, ref, actual, dtype)
                self.assertEqual(result["type"], "B")
                self.assertFalse(result["accepted"])

    def test_bf16_neg_flips_nan_sign_without_changing_payload(self):
        record = self.record("neg/special", [math.nan], dtype="bfloat16")
        record["a"]["bits"] = [0x7fc1]
        actual = math_reference(record)
        self.assertEqual(actual.view(torch.int16).item() & 0xffff, 0xffc1)

    def test_type_c_torch_budget_is_pointwise_and_not_an_or(self):
        ref = torch.ones(4)
        baseline = torch.tensor([1.25, 1.25, 1., math.inf])
        actual = torch.tensor([1.5, 1.51, 1.01, 2.])
        result = evaluate("sqrt", "forward", actual, ref, baseline, "float32")
        self.assertEqual(result["failed_indices"], [1, 2, 3])

    def test_type_d_requires_both_metrics(self):
        ref = torch.ones(1024)
        # One outlier, then a systematic error with a small maximum.
        for spread, expected in ((False, "max_abs_error"), (True, "relative_rms")):
            actual = ref.clone()
            if spread:
                baseline = ref.clone()
                baseline[0] += .125
                actual += .015625
            else:
                actual[0] += .03125
                baseline = ref + .0078125
            result = evaluate("matmul", "forward", actual, ref.double(), baseline, "float32")
            self.assertFalse(result["accepted"])
            self.assertEqual(result["failed_metrics"], [expected])

    def test_type_d_zero_tensor_and_nonfinite_results(self):
        zero = torch.zeros(8)
        result = evaluate("rms_norm", "grad_weight", zero, zero.double(), zero, "float32")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["relative_rms"], 0.)
        invalid = torch.full_like(zero, math.inf)
        for op in ("matmul", "sigmoid", "add", "neg"):
            result = evaluate(op, "forward", invalid, zero, invalid, "float32")
            self.assertFalse(result["accepted"])
            self.assertEqual(result["nonfinite_failed"], 8)

    def test_gate_rejects_unknown_stages_and_bad_metadata(self):
        x = torch.ones(2)
        with self.assertRaises(KeyError):
            evaluate("sum", "other", x, x, x, "float32")
        for actual, target, baseline in ((x, x[:1], x), (x, x, x.half()), (x.half(), x, x)):
            with self.assertRaises(ValueError):
                evaluate("sum", "forward", actual, target, baseline, "float32")

    def test_analytic_formulas_and_both_binary_gradients(self):
        s = 1 / (1 + math.exp(-4.))
        ds = math.exp(-4.) / (1 + math.exp(-4.)) ** 2
        unary = {"log": (math.log(4.), .75), "exp": (math.exp(4.), 3 * math.exp(4.)), "sigmoid": (s, 3 * ds),
                 "silu": (4 * s, 3 * (s + 4 * ds)), "sqrt": (2., .75),
                 "rsqrt": (.5, -.1875), "neg": (-4., -3.)}
        binary = {"add": (6., 3., 3.), "sub": (2., 3., -3.),
                  "mul": (8., 6., 12.), "div": (2., 1.5, -3.)}
        for dtype in TOLERANCES:
            for op, values in {**unary, **binary}.items():
                stages = ("forward", "backward") if op in UNARY else ("forward", "grad_a", "grad_b")
                for stage, value in zip(stages, values):
                    record = self.record(f"{op}/{stage}", [4.], g=[3.],
                                         b=[2.] if op in BINARY else None, dtype=dtype)
                    actual = math_reference(record)
                    expected = torch.tensor([value], dtype=torch.float64).to(getattr(torch, dtype))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_math_reference_survives_low_precision_intermediate_overflow(self):
        record = self.record("sigmoid/backward", [12.], g=[65504.], dtype="float16")
        mathematical = math_reference(record)
        self.assertEqual(mathematical.item(), torch.tensor(.40246554030972825).half().item())
        result = evaluate("sigmoid", "backward", mathematical, mathematical,
                          reference(record), "float16")
        self.assertTrue(result["accepted"])

    def test_exp_backward_uses_saved_output_not_unrounded_exponential(self):
        record = self.record("exp/backward", [12.], g=[.1], dtype="float16")
        self.assertTrue(math.isfinite(math_reference(record).item()))
        saved = self.record("exp/forward", [math.inf], dtype="float16")["a"]
        record["actual"] = saved
        record["cohorts"] = {"basic": 513, "boundary": 1, "random": 4097}
        for tensor in (record["a"], record["g"], saved):
            tensor["shape"] = [4611]
            tensor["bits"] *= 4611
        self.assertTrue(compare_record(record, saved)["accepted"])

    def test_math_special_values_and_expected_output_overflow(self):
        x = [0., -0., float("inf"), -float("inf"), float("nan")]
        expected = {"exp": [1., 1., math.inf, 0., math.nan],
                    "sigmoid": [.5, .5, 1., 0., math.nan],
                    "silu": [0., -0., math.inf, math.nan, math.nan],
                    "sqrt": [0., -0., math.inf, math.nan, math.nan],
                    "rsqrt": [math.inf, -math.inf, 0., math.nan, math.nan],
                    "neg": [-0., 0., -math.inf, math.inf, math.nan]}
        for op, values in expected.items():
            torch.testing.assert_close(math_reference(self.record(f"{op}/special", x)),
                                       torch.tensor(values), rtol=0, atol=0, equal_nan=True)
        self.assertTrue(math.isinf(math_reference(
            self.record("exp/forward", [12.], dtype="float16")).item()))

    def test_analytic_extreme_gradients_stay_in_fp64_until_final_rounding(self):
        tiny = 2. ** -149
        cases = [
            (self.record("div/grad_b", [tiny], g=[tiny], b=[tiny]), -1.),
            (self.record("rsqrt/backward", [tiny], g=[tiny]), -.5 / math.sqrt(tiny)),
            (self.record("exp/backward", [90.], g=[2. ** -100]), math.exp(90.) * 2. ** -100),
        ]
        for record, value in cases:
            expected = torch.tensor([value], dtype=torch.float64).float()
            torch.testing.assert_close(math_reference(record), expected, rtol=0, atol=0)
        record = self.record("div/special", [1., -1., 0.], b=[0., 0., 0.])
        torch.testing.assert_close(math_reference(record),
                                   torch.tensor([math.inf, -math.inf, math.nan]),
                                   rtol=0, atol=0, equal_nan=True)

    def test_bits_and_strided_offset(self):
        for dtype, bits in {
            "float32": [0x80000000, 1, 0x7f800000, 0x7fc00000],
            "float16": [0x8000, 1, 0x7c00, 0x7e00],
            "bfloat16": [0x8000, 1, 0x7f80, 0x7fc0],
        }.items():
            with self.subTest(dtype=dtype):
                x = decode({"shape": [4], "stride": [3], "offset": 2, "bits": bits}, dtype)
                self.assertEqual(x.stride(), (3,))
                self.assertEqual(x.storage_offset(), 2)
                self.assertTrue(torch.signbit(x[0]))
                self.assertGreater(x[1].item(), 0)
                self.assertTrue(math.isinf(x[2].item()))
                self.assertTrue(math.isnan(x[3].item()))
                raw_type = torch.int32 if dtype == "float32" else torch.int16
                mask = 0xffffffff if dtype == "float32" else 0xffff
                self.assertEqual([v & mask for v in x.contiguous().view(raw_type).tolist()], bits)

    def test_wrong_values_fail_all_dtypes(self):
        for dtype in TOLERANCES:
            a = torch.tensor([1., 2., float("inf"), float("nan")], dtype=getattr(torch, dtype))
            b = torch.tensor([2., 2., -float("inf"), 1.], dtype=a.dtype)
            result = evaluate("sigmoid", "forward", a, b, b, dtype)
            self.assertEqual(result["failed_indices"], [0, 2, 3])
            self.assertEqual(result["nonfinite_failed"], 2)

    def test_matching_nan_inf_and_small_zero_difference(self):
        a = torch.tensor([float("nan"), float("inf"), -float("inf"), 0., -0.])
        b = torch.tensor([float("nan"), float("inf"), -float("inf"), 1e-10, 0.])
        result = evaluate("sigmoid", "forward", a, b, b, "float32")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["zero_mismatch"], 1)
        self.assertEqual(result["zero_sign_mismatch"], 1)

    def test_real_autograd_uses_supplied_upstream(self):
        a = {"shape": [2], "stride": [2], "offset": 0, "bits": [0, 0]}
        g = {"shape": [2], "stride": [2], "offset": 1, "bits": [0x40000000, 0xc0400000]}
        result = reference({"name": "exp/backward", "dtype": "float32",
                            "device": "cpu", "a": a, "g": g})
        self.assertEqual(result.tolist(), [2., -3.])

    def test_inventory_cannot_silently_drop_or_duplicate_cases(self):
        records = [{"name": f"{op}/{stage}", "dtype": dtype, "device": "cpu"}
                   for dtype in TOLERANCES for op in UNARY + BINARY
                   for stage in (("special", "forward", "backward") if op in UNARY
                                 else ("special", "forward", "grad_a", "grad_b"))]
        for record in records:
            special = record["name"].endswith("/special")
            record["cohorts"] = ({"special": 5} if special else
                                 {"basic": 513, "boundary": 1, "random": 4097})
            record["a"] = {"bits": [0] * sum(record["cohorts"].values())}
        validate_inventory(records, "cpu")
        for bad in (records[:-1], records + [records[0]]):
            with self.assertRaises(ValueError):
                validate_inventory(bad, "cpu")
        with self.assertRaises(ValueError):
            validate_inventory(records, "cuda")
        changed = copy.deepcopy(records)
        changed[2]["a"] = {"bits": [1]}
        with self.assertRaises(ValueError):
            validate_inventory(changed, "cpu")

    def test_one_error_fails_any_cohort(self):
        for dtype in TOLERANCES:
            record = self.record("silu/backward", [1.] * 5330, dtype=dtype)
            record["cohorts"] = {"basic": 513, "boundary": 720, "random": 4097}
            ref = torch.ones(5330, dtype=getattr(torch, dtype))
            for index, cohort in ((0, "basic"), (512, "basic"), (513, "boundary"),
                                  (1232, "boundary"), (1233, "random"), (5329, "random")):
                actual = ref.clone()
                actual[index] = 2
                verdict = evaluate("silu", "backward", actual, ref, ref, dtype)
                self.assertFalse(verdict["accepted"])
                group = accept_cohorts(record, verdict)[cohort]
                self.assertFalse(group["accepted"])
                self.assertEqual(group["failed_indices"], [index])
        special = self.record("exp/special", [0., 1., 2., 3., 4.])
        special["cohorts"] = {"special": 5}
        verdict = evaluate("exp", "special", torch.ones(5), torch.zeros(5), torch.zeros(5), "float32")
        self.assertFalse(accept_cohorts(special, verdict)["special"]["accepted"])

    def test_cohort_metadata_must_cover_all_samples(self):
        record = self.record("silu/forward", [1.] * 5330)
        valid = {"basic": 513, "boundary": 720, "random": 4097}
        for counts in ({}, {"special": 5330}, {**valid, "extra": 1},
                       {**valid, "basic": 512}, {**valid, "random": 4096},
                       {**valid, "boundary": 719}, {**valid, "boundary": 0},
                       {**valid, "boundary": -1}, {**valid, "boundary": 720.0}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                cohort_ranges({**record, "cohorts": counts})
        record["cohorts"] = valid
        self.assertEqual(cohort_ranges(record),
                         {"basic": (0, 513), "boundary": (513, 1233), "random": (1233, 5330)})


if __name__ == "__main__":
    unittest.main()
