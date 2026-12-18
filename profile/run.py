"""Run a mini-infer workload under NVIDIA Nsight Systems or Nsight Compute."""

import argparse
from concurrent.futures import Future, TimeoutError as StartupTimeout
from datetime import datetime
from http.client import HTTPConnection, HTTPException
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from time import monotonic
from urllib.parse import urlsplit


def read_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("run.py requires PyYAML: python -m pip install pyyaml") from exc
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def workload(mode, build, config, profile, options):
    if mode == "operator":
        return [build / "profile/ops/profile_ops", "--config", profile]
    if mode == "online":
        return [build / "src/server/mini_infer_server", "--config", config]
    if mode != "offline":
        raise ValueError("mode must be online, offline or operator")
    target = options["offline"]["target"]
    if target not in ("latency", "throughput"):
        raise ValueError("offline.target must be latency or throughput")
    args = [build / "benchmarks" / target, "--config", config]
    if target == "throughput":
        batch = options["offline"]["mode"]
        if batch not in ("fixed", "continuous"):
            raise ValueError("offline.mode must be fixed or continuous")
        args.extend(["--mode", batch])
    return args


def ncu_options(settings):
    # Only kernels inside a measured iteration, never setup or warmup.
    args = ["--nvtx", "--nvtx-include", "mini_infer@measure/", "--page", "details"]
    for key in ("set", "kernel_name", "launch_skip", "launch_count"):
        value = settings.get(key)
        if value is None:
            continue
        if key.startswith("launch_"):
            if type(value) is not int or value < (1 if key == "launch_count" else 0):
                raise ValueError(f"invalid ncu.{key}: {value}")
        elif not isinstance(value, str) or not value or value.startswith("-"):
            raise ValueError(f"invalid ncu.{key}: {value}")
        args.extend(["--" + key.replace("_", "-"), str(value)])
    return args


def relay(stream, address):
    # Use the address printed by this server, including dynamically assigned ports.
    for line in stream:
        print(line, end="", flush=True)
        if not address.done() and "HEALTHY | GET " in line:
            address.set_result(line.split("HEALTHY | GET ", 1)[1].strip())
    if not address.done():
        address.set_exception(RuntimeError("server exited before /health was ready"))


def check_health(url):
    address = urlsplit(url)
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(address.hostname, address.hostname)
    conn = HTTPConnection(host, address.port, timeout=5)
    try:
        conn.request("GET", "/health")
        if conn.getresponse().status != 200:
            raise RuntimeError(f"server not ready: {url}")
    finally:
        conn.close()


def nsys_kill_option():
    # Both profile and shutdown take a boolean on Windows, a signal on Linux.
    return "--kill=true" if sys.platform == "win32" else "--kill=sigterm"


def stop_session(process, session):
    # Stop flushes the report. Some versions keep the server alive until shutdown.
    for action, timeout in ((["stop"], 1), (["shutdown", nsys_kill_option()], 30)):
        if process.poll() is not None:
            return
        subprocess.run(["nsys", *action, f"--session={session}"], check=False)
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
    process.terminate()
    raise RuntimeError(f"nsys failed to close session {session}")


def interruptible_wait(wait, timeout):
    if sys.platform != "win32":
        return wait(timeout=timeout)
    # Windows can defer Python's Ctrl+C handler until a blocking wait returns.
    interval = 0.25
    deadline = math.inf if timeout is None else monotonic() + timeout
    while True:
        remaining = max(0, deadline - monotonic())
        try:
            return wait(timeout=min(interval, remaining))
        except (StartupTimeout, subprocess.TimeoutExpired):
            if remaining <= interval:
                raise


def online(command, env, duration, session):
    if duration is not None and (type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0):
        raise ValueError("nsys.duration must be null or a positive number of seconds")
    # Ctrl+C belongs to the launcher. Stop only this capture and let nsys finish its report.
    if sys.platform == "win32":
        isolation = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        isolation = {"start_new_session": True}
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", **isolation) as process:
        address = Future()
        output = threading.Thread(target=relay, args=(process.stdout, address))
        output.start()
        try:
            try:
                url = interruptible_wait(address.result, 300)
            except StartupTimeout as exc:
                raise RuntimeError("server did not report readiness within 300 seconds") from exc
            check_health(url)
            end = "Ctrl+C to stop" if duration is None else f"stopping in {duration} s"
            print(f"Ready for requests; {end}.", flush=True)
            status = interruptible_wait(process.wait, duration)
            raise RuntimeError(f"server exited during capture (exit {status})")
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            print("Stopping capture ...", flush=True)
        finally:
            stop_session(process, session)
            output.join()
        if process.returncode != 0:
            raise RuntimeError(f"nsys profile exited with status {process.returncode}")


def run(args):
    config = args.config.resolve()
    profile = (config.parent / read_yaml(config)["profile"]).resolve()
    options = read_yaml(profile)
    mode = args.mode or options["mode"]
    tool = args.tool or options["tool"]
    target = workload(mode, args.build_dir.resolve(), config, profile, options)
    if sys.platform == "win32":
        exe = target[0].with_suffix(".exe")
        # Ninja writes directly to the target directory. Visual Studio adds the configuration.
        configs = ("", "Release", "RelWithDebInfo", "MinSizeRel", "Debug")
        candidates = (exe.parent / cfg / exe.name for cfg in configs)
        target[0] = next((path for path in candidates if path.is_file()), exe)
    if not target[0].is_file():
        raise ValueError(f"missing executable: {target[0]} (check --build-dir and CMake options)")

    output = (profile.parent / options["output_dir"]).resolve()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    report = output / f"{mode}-{stamp}.{tool}-rep"
    if tool == "nsys":
        trace = "cuda,nvtx,osrt" if sys.platform == "linux" else "cuda,nvtx"
        command = ["nsys", "profile", "--sample=none", f"--trace={trace}"]
        if mode == "online":
            session = f"mini-{os.getpid()}-{stamp}"
            command.extend([f"--session-new={session}", "--show-output=true", nsys_kill_option()])
    elif tool == "ncu" and mode != "online":
        command = ["ncu", *ncu_options(options.get("ncu", {}))]
    else:
        raise ValueError("use nsys for online; use nsys or ncu for offline and operator")

    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MINI_INFER_PROFILE=str(profile), MINI_INFER_PROFILE_TOOL=tool)
    command.extend(["-o", report, *target])
    if mode == "online":
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        online(command, env, options.get("nsys", {}).get("duration"), session)
    else:
        subprocess.run(command, env=env, check=True)
    if not report.is_file() or not report.stat().st_size:
        raise RuntimeError(f"no report generated: {report}")
    print(f"Report: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="main YAML with a profile path")
    parser.add_argument("--build-dir", type=Path, default=Path("build/profile"))
    parser.add_argument("--mode", choices=["online", "offline", "operator"])
    parser.add_argument("--tool", choices=["nsys", "ncu"])
    try:
        run(parser.parse_args())
    except KeyError as exc:
        parser.error(f"missing configuration field: {exc}")
    except (OSError, TypeError, ValueError, RuntimeError, HTTPException, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
