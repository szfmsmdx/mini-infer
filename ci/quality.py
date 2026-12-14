"""Check the lines introduced by this change. Run from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


CPP = {".h", ".hpp", ".cuh", ".c", ".cc", ".cpp", ".cxx", ".cu"}
HEADERS = {".h", ".hpp"}
PRODUCT = {"src", "include", "examples"}
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
CUDA_MACRO = re.compile(r"\b(?:ENABLE_CUDA|__CUDACC__|__CUDA_ARCH__)\b")


def git(*args):
    return subprocess.check_output(["git", "--literal-pathspecs", *args]).decode("utf-8")


def cuda_lines(source):
    """Track CUDA guards on each revision, including the directives themselves."""
    if not CUDA_MACRO.search(source):
        return set()
    # Preserve line numbers and quoted literals while dropping comments.
    source = re.sub(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*[\s\S]*?\*/''',
                    lambda m: " " + "\n" * m[0].count("\n") if m[0].startswith("/") else m[0], source)
    guarded = set()
    stack = []
    lines = iter(enumerate(source.splitlines(), 1))
    for start, line in lines:
        end = start
        while line.endswith("\\"):
            end, continuation = next(lines, (end, ""))
            line = line[:-1] + continuation
        directive = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        guard_line = False
        if directive:
            op, expr = directive[1], directive[2].strip()
            cuda = bool(CUDA_MACRO.search(expr))
            if op in {"ifdef", "ifndef", "if"}:
                # (current arm, alternative arm). For compound expressions check both.
                stack.append((cuda and op != "ifndef", cuda and op != "ifdef"))
                guard_line = cuda
            elif stack:
                active, alternative = stack[-1]
                guard_line = active or alternative
                if op == "else":
                    stack[-1] = (alternative, active)
                elif op == "elif":
                    stack[-1] = (alternative or cuda, guard_line or cuda)
                    guard_line |= cuda
                elif op == "endif":
                    stack.pop()
        if line.strip() and (guard_line or any(active for active, _ in stack)):
            guarded.update(range(start, end + 1))
    return guarded


def changes(base, *, check_cuda=True):
    base = git("merge-base", base, "HEAD").strip()
    entries = iter(git("diff", "--name-status", "--find-renames", "-z", base, "HEAD").split("\0")[:-1])
    changed, cuda = {}, {}
    for status in entries:
        old = new = next(entries)
        if status.startswith("R"):
            new = next(entries)
        path = Path(new)
        if status in {"D", "R100"} or path.suffix not in CPP or path.parts[0] == "3rdparty":
            continue
        old_blob, new_blob = f"{base}:{old}", f"HEAD:{new}"
        # Compare blobs for a rename so only edits to the new file count.
        revisions = [base, "HEAD", "--", new] if status == "A" else [old_blob, new_blob]
        diff = git("diff", "--no-ext-diff", "--no-textconv", "--unified=0", *revisions)
        after = []
        for line in diff.splitlines():
            match = HUNK.match(line)
            if match and (count := int(match[4] or 1)):
                start = int(match[3])
                after.append([start, start + count - 1])
        if not after:
            continue
        changed[new] = after
        if check_cuda and path.parts[0] in PRODUCT and path.suffix not in {".cu", ".cuh"}:
            guarded = cuda_lines(git("show", new_blob))
            affected = {number for number in guarded if any(start <= number <= end for start, end in after)}
            if affected:
                cuda[new] = affected
    return changed, cuda


def lint_inputs(units, host):
    """Select changed files and the C++ commands Clang may borrow for headers."""
    root = Path.cwd()
    compiled, header_units = set(), []
    for unit in units:
        source = (Path(unit["directory"]) / unit["file"]).resolve()
        if not source.is_relative_to(root):
            continue
        relative = source.relative_to(root)
        if "_deps" in relative.parts:
            continue
        compiled.add(source)
        # Otherwise e.g. exp.h can borrow yaml-cpp's exp.cpp flags and lose our include paths.
        if relative.parts[0] in {"src", "examples", "tests"} and source.suffix in {".cpp", ".cc", ".cxx"}:
            header_units.append(unit)

    sources = []
    for name in host:
        source = (root / name).resolve()
        if not source.is_relative_to(root) or "_deps" in source.relative_to(root).parts:
            continue
        if source.suffix in HEADERS or source in compiled:
            sources.append(name)
    return sources, header_units


def lint(changed, build, jobs):
    for name, ranges in changed.items():
        args = [f"--lines={start}:{end}" for start, end in ranges]
        subprocess.run(["clang-format-18", "--dry-run", "--Werror", *args, "--", name], check=True)

    host = {name: ranges for name, ranges in changed.items() if Path(name).suffix not in {".cu", ".cuh"}}
    if not host:
        return
    units = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    sources, header_units = lint_inputs(units, host)

    def run_tidy(name):
        source = Path.cwd() / name
        database = header_db if source.suffix in HEADERS else build
        # Match both Git and native paths, without repeating the entire diff on every command line.
        filters = [{"name": "/" + name, "lines": host[name]}]
        if os.sep != "/":
            filters.append({"name": os.sep + str(Path(name)), "lines": host[name]})
        command = ["clang-tidy-18", "-p", str(database), "--quiet", "--line-filter=" + json.dumps(filters), str(source)]
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    print(f"clang-tidy: checking {len(sources)} files, up to {jobs} parallel jobs", flush=True)
    first_failure = None
    with tempfile.TemporaryDirectory() as header_db, ThreadPoolExecutor(max_workers=jobs) as pool:
        if any(Path(name).suffix in HEADERS for name in sources):
            (Path(header_db) / "compile_commands.json").write_text(json.dumps(header_units), encoding="utf-8")
        for result in pool.map(run_tidy, sources):
            sys.stdout.buffer.write(result.stdout)
            sys.stdout.flush()
            if result.returncode and first_failure is None:
                first_failure = result
    if first_failure is not None:
        first_failure.check_returncode()


def coverage_lines(report):
    # A header can appear in multiple translation units; a hit in any one counts.
    files = {}
    for item in ET.parse(report).iter("class"):
        path = Path(item.attrib["filename"])
        if path.is_absolute():
            path = path.relative_to(Path.cwd())
        if not path.parts or path.parts[0] not in PRODUCT:
            continue
        lines = files.setdefault(path.as_posix(), {})
        for line in item.findall("lines/line"):
            number = int(line.attrib["number"])
            lines[number] = lines.get(number, False) or int(line.attrib["hits"]) > 0
    if not any(files.values()):
        raise ValueError("Coverage report contains no measured production lines")
    return files


def assess(files, changed, cuda=None):
    total = sum(len(lines) for lines in files.values())
    hits = sum(sum(lines.values()) for lines in files.values())
    patch = patch_hits = 0
    unmeasured = []
    cuda = cuda or {}
    for name, ranges in changed.items():
        path = Path(name)
        if path.parts[0] not in PRODUCT or path.suffix not in CPP:
            continue
        # Headers may contain only declarations. Count reported lines and CUDA-only changes below.
        lines = files.get(name, {})
        if path.suffix in {".cu", ".cuh"} or (not lines and path.suffix not in {".h", ".hpp"}):
            patch += sum(end - start + 1 for start, end in ranges)
            unmeasured.append(name)
            continue
        measured = {number: hit for number, hit in lines.items()
                    if any(start <= number <= end for start, end in ranges)}
        cuda_only = cuda.get(name, set()) - measured.keys()
        patch += len(measured) + len(cuda_only)
        patch_hits += sum(measured.values())
        if cuda_only:
            unmeasured.append(name)
    needs_waiver = hits * 100 < total * 60 or patch_hits * 100 < patch * 70
    return hits, total, patch_hits, patch, sorted(unmeasured), needs_waiver


def ratio(hit, total):
    return f"{hit}/{total} ({hit / total:.2%})" if total else "N/A (no eligible changed lines)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["lint", "coverage"])
    parser.add_argument("base")
    parser.add_argument("input", type=Path)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                        help="concurrent clang-tidy jobs for lint (default: up to 4)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    changed, cuda = changes(args.base, check_cuda=args.command == "coverage")
    if args.command == "lint":
        lint(changed, args.input, args.jobs)
        return
    hits, total, ph, pn, missing, waiver = assess(coverage_lines(args.input), changed, cuda)
    is_pr = os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
    summary = (f"### CPU line coverage\n\n| Scope | Hits | Minimum |\n|---|---:|---:|\n"
               f"| Production | {ratio(hits, total)} | 60% |\n| PR additions | {ratio(ph, pn)} | 70% |\n")
    if missing:
        summary += "\nChanged lines counted as uncovered without CPU measurement: " + ", ".join(f"`{p}`" for p in missing) + "\n"
    print(summary)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(summary)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print("waiver=" + str(waiver and is_pr).lower(), file=stream)
    elif waiver:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
