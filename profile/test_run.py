"""Exercise the online launcher without a GPU, Nsight, PyYAML or a server."""

from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch, sentinel

import run


class OnlineCaptureTest(unittest.TestCase):
    def setUp(self):
        self.url = "http://127.0.0.1:43210/health"
        self.process = Mock(returncode=0)
        self.process.stdout = io.StringIO(f"HEALTHY | GET {self.url}\n")
        self.process.poll.return_value = None
        self.control = Mock()

    def launch(self, platform, duration=None):
        def popen(command, **kwargs):
            self.command = command
            self.options = kwargs
            command[command.index("-o") + 1].write_bytes(b"report")
            return nullcontext(self.process)

        with TemporaryDirectory() as directory:
            build = Path(directory).resolve()
            binary = "Release/mini_infer_server.exe" if platform == "win32" else "mini_infer_server"
            server = build / "src/server" / binary
            server.parent.mkdir(parents=True)
            server.touch()
            args = SimpleNamespace(config=build / "main.yaml", build_dir=build, mode="online", tool="nsys")
            configs = [{"profile": "profile.yaml"}, {"output_dir": ".", "nsys": {"duration": duration}}]
            with (
                patch.object(sys, "platform", platform),
                patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", sentinel.new_group, create=True),
                patch.object(subprocess, "Popen", popen),
                patch.object(subprocess, "run", self.control),
                patch.object(run.signal, "signal"),
                patch.object(run, "read_yaml", side_effect=configs),
                patch.object(run, "check_health") as health,
                redirect_stdout(io.StringIO()),
            ):
                run.run(args)
            health.assert_called_once_with(self.url)
            self.assertIn(server, self.command)

    def assert_shutdown(self, kill):
        self.assertIn(kill, self.command)
        session = next(arg.split("=", 1)[1] for arg in self.command if str(arg).startswith("--session-new="))
        self.assertEqual([call.args[0] for call in self.control.call_args_list], [
            ["nsys", "stop", f"--session={session}"],
            ["nsys", "shutdown", kill, f"--session={session}"],
        ])
        self.process.terminate.assert_not_called()

    def test_windows_ctrl_c_stops_only_the_launched_session(self):
        # A short polling timeout isn't the end of an unbounded capture.
        self.process.wait.side_effect = [
            subprocess.TimeoutExpired("nsys", 0.25), KeyboardInterrupt,
            subprocess.TimeoutExpired("nsys", 1), 0,
        ]
        self.launch("win32")
        self.assertIs(self.options["creationflags"], sentinel.new_group)
        self.assertNotIn("start_new_session", self.options)
        self.assertLessEqual(self.process.wait.call_args_list[0].kwargs["timeout"], 1)
        self.assert_shutdown("--kill=true")

    def test_linux_duration_uses_sigterm(self):
        self.process.wait.side_effect = [
            subprocess.TimeoutExpired("nsys", 5), subprocess.TimeoutExpired("nsys", 1), 0,
        ]
        self.launch("linux", duration=5)
        self.assertTrue(self.options["start_new_session"])
        self.assertNotIn("creationflags", self.options)
        self.assertEqual(self.process.wait.call_args_list[0].kwargs["timeout"], 5)
        self.assert_shutdown("--kill=sigterm")

    def test_windows_stop_can_finish_without_shutdown(self):
        self.process.wait.side_effect = [subprocess.TimeoutExpired("nsys", 0.1), 0]
        self.launch("win32", duration=0.1)
        self.control.assert_called_once()
        self.assertEqual(self.control.call_args.args[0][:2], ["nsys", "stop"])

    def test_failed_start_is_not_a_successful_capture(self):
        self.process.stdout = io.StringIO("")
        self.process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "before /health"):
            self.launch("win32")
        self.control.assert_not_called()

    def test_stuck_session_reports_failure_even_if_a_report_exists(self):
        self.process.wait.side_effect = [
            KeyboardInterrupt, subprocess.TimeoutExpired("nsys", 1), subprocess.TimeoutExpired("nsys", 30),
        ]
        with self.assertRaisesRegex(RuntimeError, "failed to close session"):
            self.launch("win32")
        self.process.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
