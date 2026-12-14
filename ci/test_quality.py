from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import os
import subprocess
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

import quality


class LintPolicy(unittest.TestCase):
    def test_changed_header_does_not_expand_to_all_translation_units(self):
        root = Path.cwd()
        units = [
            {"directory": str(root), "file": "src/a.cpp"},
            {"directory": str(root / "src"), "file": "a.cpp"},
            {"directory": str(root), "file": "tests/a_test.cpp"},
            {"directory": str(root), "file": "build/generated/local.cpp"},
            {"directory": str(root), "file": "build/lint/_deps/lib-src/a.cpp"},
            {"directory": str(root.parent), "file": "outside.cpp"},
            {"directory": str(root), "file": "src/helper.c"},
        ]
        header = "include/mini_infer/core/tensor/tensor.h"
        sources, commands = quality.lint_inputs(units, {header: [[2, 3]]})
        self.assertEqual(sources, [header])
        self.assertEqual(commands, units[:3])
        changed = {name: [[1, 1]] for name in (
            header, "include/api.hpp", "src/a.cpp", "src/not_in_cpu_build.cpp",
            "build/lint/_deps/lib-src/a.cpp", "build/lint/_deps/lib-src/a.h", "../outside.cpp",
        )}
        self.assertEqual(quality.lint_inputs(units, changed)[0], [header, "include/api.hpp", "src/a.cpp"])

    def test_cuda_only_changes_need_format_but_no_cpu_database(self):
        with patch.object(quality.subprocess, "run") as run:
            quality.lint({"src/kernel.cu": [[1, 3]], "src/helper.cuh": [[7, 7]]}, Path("unused"), jobs=1)
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ["clang-format-18", "--dry-run", "--Werror", "--lines=1:3", "--", "src/kernel.cu"],
            ["clang-format-18", "--dry-run", "--Werror", "--lines=7:7", "--", "src/helper.cuh"],
        ])

    def test_parallel_lint_preserves_line_filter_and_reports_failed_unit(self):
        changed = {"include/api.h": [[2, 3]], "src/second.cpp": [[5, 5]]}
        rendezvous = Barrier(2, timeout=10)

        def run(args, **kwargs):
            if args[0] == "clang-format-18":
                return subprocess.CompletedProcess(args, 0)
            self.assertEqual(args[0], "clang-tidy-18")
            name = Path(args[-1]).relative_to(Path.cwd()).as_posix()
            database = Path(args[2]) / "compile_commands.json"
            commands = json.loads(database.read_text(encoding="utf-8"))
            expected_files = ["src/first.cpp", "src/second.cpp"]
            if name == "src/second.cpp":
                expected_files.append("build/lint/_deps/lib-src/api.cpp")
            self.assertEqual([entry["file"] for entry in commands], expected_files)
            filters = json.loads(args[-2].split("=", 1)[1])
            expected = {"/" + name: changed[name]}
            if os.name == "nt":
                expected["\\" + name.replace("/", "\\")] = changed[name]
            self.assertEqual({item["name"]: item["lines"] for item in filters}, expected)
            rendezvous.wait()  # Neither invocation can finish before the other one starts.
            name = Path(args[-1]).name
            return subprocess.CompletedProcess(args, int(name == "second.cpp"), stdout=f"{name}\n".encode())

        with tempfile.TemporaryDirectory() as directory, io.TextIOWrapper(io.BytesIO(), encoding="utf-8") as output:
            build = Path(directory)
            (build / "compile_commands.json").write_text(json.dumps([
                {"directory": str(Path.cwd()), "file": name}
                for name in ("src/first.cpp", "src/second.cpp", "build/lint/_deps/lib-src/api.cpp")
            ]), encoding="utf-8")
            with patch.object(quality.subprocess, "run", side_effect=run), redirect_stdout(output):
                with self.assertRaises(subprocess.CalledProcessError) as failed:
                    quality.lint(changed, build, jobs=2)
            self.assertEqual(Path(failed.exception.cmd[-1]).name, "second.cpp")
            self.assertTrue(output.buffer.getvalue().endswith(b"api.h\nsecond.cpp\n"))


class CoveragePolicy(unittest.TestCase):
    def test_thresholds_are_inclusive_and_independent(self):
        changed = {"src/a.cpp": [[1, 10]]}
        lines = {i: i <= 7 or 11 <= i <= 15 for i in range(1, 21)}
        self.assertEqual(quality.assess({"src/a.cpp": lines}, changed), (12, 20, 7, 10, [], False))
        lines[15] = False  # 55% overall, 70% patch
        self.assertTrue(quality.assess({"src/a.cpp": lines}, changed)[-1])
        lines[7], lines[15], lines[16] = False, True, True  # 60% overall, 60% patch
        self.assertTrue(quality.assess({"src/a.cpp": lines}, changed)[-1])

    def test_unmeasured_sources(self):
        files = {"src/a.cpp": {5: True}}
        self.assertEqual(quality.assess(files, {}), (1, 1, 0, 0, [], False))
        for name in ("src/unused.cpp", "src/backend/cuda/kernel.cu", "include/kernel.cuh"):
            with self.subTest(name=name):
                self.assertEqual(quality.assess(files, {name: [[1, 3]]}), (1, 1, 0, 3, [name], True))

    def test_unmeasured_headers_do_not_dilute_patch_coverage(self):
        files = {"src/a.cpp": {5: True}, "include/empty.hpp": {}}
        headers = {"include/new.h": [[1, 14]], "include/empty.hpp": [[2, 4]]}
        self.assertEqual(quality.assess(files, headers), (1, 1, 0, 0, [], False))
        changed = {**headers, "src/a.cpp": [[5, 5]]}
        self.assertEqual(quality.assess(files, changed), (1, 1, 1, 1, [], False))

    def test_header_counts_measured_lines_and_unmeasured_cuda_lines_once(self):
        files = {"include/inline.h": {2: True, 3: False, 8: True}}
        changed = {"include/inline.h": [[1, 5]], "src/mixed.hpp": [[1, 6]]}
        cuda = {"include/inline.h": {2, 4}, "src/mixed.hpp": {3}}
        self.assertEqual(quality.assess(files, changed, cuda),
                         (2, 3, 1, 4, ["include/inline.h", "src/mixed.hpp"], True))

    def test_cuda_uses_the_same_patch_threshold(self):
        files = {"src/cpu.cpp": dict.fromkeys(range(1, 8), True)}
        changed = {"src/cpu.cpp": [[1, 7]], "src/kernel.cu": [[1, 3]],
                   "examples/config.yaml": [[1, 20]], "README.md": [[1, 20]],
                   "tests/kernel_test.cu": [[1, 20]]}
        self.assertEqual(quality.assess(files, changed), (7, 7, 7, 10, ["src/kernel.cu"], False))
        changed["src/kernel.cu"] = [[1, 4]]
        self.assertTrue(quality.assess(files, changed)[-1])

    def test_report_merges_hits_and_rejects_empty_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.xml"
            classes = ''.join(f'<class filename="include/x.h"><lines><line number="3" hits="{n}"/>'
                              '</lines></class>' for n in (0, 1, 0))
            report.write_text(f"<coverage>{classes}</coverage>")
            self.assertEqual(quality.coverage_lines(report), {"include/x.h": {3: True}})
            report.write_text("<coverage/>")
            with self.assertRaises(ValueError):
                quality.coverage_lines(report)

    def test_cuda_guards_keep_cpu_only_arms_out_of_approval(self):
        for op, gpu, cpu in (("ifdef", 2, 4), ("ifndef", 4, 2)):
            text = f"#{op} ENABLE_CUDA\nfirst();\n#else\nsecond();\n#endif"
            lines = quality.cuda_lines(text)
            self.assertIn(gpu, lines)
            self.assertNotIn(cpu, lines)
            self.assertTrue({1, 3, 5} <= lines)
        lines = quality.cuda_lines("#if OTHER\na();\n#elif defined(ENABLE_CUDA)\nb();\n#endif")
        self.assertEqual(lines, {3, 4, 5})

class GitChanges(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        self.git("init", "-q")
        Path("src").mkdir()

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
                       check=True, capture_output=True)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "test")

    def test_rename_only_and_rename_with_one_edit(self):
        old = Path("src/a b.cpp")
        old.write_text("".join(f"int variable_{i};\n" for i in range(10)))
        self.commit()
        new = old.rename("src/renamed.cpp")
        self.commit()
        self.assertEqual(quality.changes("HEAD~1"), ({}, {}))
        new.write_text(new.read_text().replace("variable_4", "replacement"))
        self.commit()
        self.assertEqual(quality.changes("HEAD~2")[0], {"src/renamed.cpp": [[5, 5]]})

    def test_cuda_deletions_and_hidden_lines_in_measured_file(self):
        kernel, header, mixed = map(Path, ("src/kernel.cu", "src/helper.cuh", "src/runtime.cpp"))
        kernel.write_text("keep();\nremoved();\n")
        header.write_text("helper();\n")
        src = "#ifdef ENABLE_CUDA\n#if OTHER\nold_gpu();\n#endif\n#endif\ncpu();\n"
        mixed.write_text(src)
        self.commit()
        kernel.write_text("keep();\n")
        header.unlink()
        mixed.write_text(src.replace("old_gpu", "new_gpu"))
        self.commit()
        changed, cuda = quality.changes("HEAD~1")
        self.assertEqual(changed, {"src/runtime.cpp": [[3, 3]]})
        self.assertEqual(cuda, {"src/runtime.cpp": {3}})
        self.assertEqual(quality.changes("HEAD~1", check_cuda=False), (changed, {}))
        self.assertEqual(quality.assess({"src/runtime.cpp": {6: True}}, changed, cuda),
                         (1, 1, 0, 1, ["src/runtime.cpp"], True))
        mixed.write_text(mixed.read_text().replace("new_gpu();\n", ""))
        self.commit()
        self.assertEqual(quality.changes("HEAD~1"), ({}, {}))
        mixed.write_text(mixed.read_text().replace("#if OTHER", "// note\n#if OTHER").replace("cpu();", "cpu2();"))
        self.commit()
        self.assertFalse(quality.changes("HEAD~1")[1])

    def test_na_patch_does_not_require_approval(self):
        Path("src/a.cpp").write_text("void f() {}\n")
        self.commit()
        report, output, summary = map(Path, (".git/report.xml", ".git/out", ".git/summary"))
        report.write_text('<coverage><class filename="src/a.cpp"><lines>'
                          '<line number="1" hits="1"/></lines></class></coverage>')
        for filename in ("README.md", ".github/workflows/cpp-correctness.yml"):
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Update\n")
            self.commit()
            for event in ("pull_request", "push"):
                with self.subTest(filename=filename, event=event), patch.dict(
                        os.environ, GITHUB_EVENT_NAME=event, GITHUB_OUTPUT=str(output),
                        GITHUB_STEP_SUMMARY=str(summary)), patch(
                        "sys.argv", ["quality.py", "coverage", "HEAD~1", str(report)]):
                    output.write_text("")
                    summary.write_text("")
                    quality.main()
                    self.assertEqual(output.read_text().strip(), "waiver=false")
                    self.assertIn("| PR additions | N/A", summary.read_text())

    def test_push_reports_low_coverage_without_requesting_approval(self):
        source = Path("src/a.cpp")
        source.write_text("void f() {}\n")
        self.commit()
        source.write_text("void g() {}\n")
        self.commit()
        Path("report.xml").write_text('<coverage><class filename="src/a.cpp"><lines>'
                                     '<line number="1" hits="0"/></lines></class></coverage>')
        for event, expected in (("pull_request", "true"), ("push", "false")):
            with self.subTest(event=event), patch.dict(os.environ, GITHUB_EVENT_NAME=event,
                    GITHUB_OUTPUT="out", GITHUB_STEP_SUMMARY="summary"), \
                    patch("sys.argv", ["quality.py", "coverage", "HEAD~1", "report.xml"]):
                Path("out").write_text("")
                quality.main()
                self.assertEqual(Path("out").read_text().strip(), f"waiver={expected}")


if __name__ == "__main__":
    unittest.main()
