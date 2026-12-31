"""`detach.start`: the process outlives a kill of its launcher's process tree, logs to its file, and gets a scope where it
can."""

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

RES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RES))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import detach
from test_eval import _alive


def _tree(root: int) -> list[int]:
    """``root`` and all its descendants by parent pid, as a tree kill finds them."""
    rows = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True).stdout.splitlines()
    pairs = [tuple(map(int, r.split())) for r in rows]
    found = level = [root]
    while level:
        level = [child for child, parent in pairs if parent in level]
        found = found + level
    return found


class DetachTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_the_run_survives_a_kill_of_its_launchers_process_tree(self) -> None:
        code = (
            f"import sys, time; sys.path.insert(0, {str(RES)!r}); import detach\n"
            "print(detach.start(['sleep', '60']), flush=True); time.sleep(60)"
        )
        launcher = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        self.addCleanup(launcher.stdout.close)
        pid = int(launcher.stdout.readline())
        self.addCleanup(lambda: _alive(pid) and os.kill(pid, signal.SIGKILL))
        for p in _tree(launcher.pid):
            os.kill(p, signal.SIGKILL)
        launcher.wait()
        time.sleep(0.2)
        self.assertTrue(_alive(pid))
        self.assertEqual(os.getpgid(pid), pid, "its group is what a stop signals")

    def test_output_goes_to_the_log_and_the_pid_is_the_commands(self) -> None:
        log = self.tmp / "log"
        ask = detach._ask  # a real scope wherever a user manager runs, lingering or not
        with (
            mock.patch.object(detach, "_ask", lambda *cmd: "yes" if cmd[0] == "loginctl" else ask(*cmd)),
            log.open("w") as f,
        ):
            pid = detach.start(["bash", "-c", 'echo "$$ $1"; echo err >&2', "_", "a b $$ ${HOME}"], f)
        for _ in range(50):
            if "err" in log.read_text():
                break
            time.sleep(0.1)
        self.assertTrue(log.read_text().endswith(f"{pid} a b $$ ${{HOME}}\nerr\n"), log.read_text())

    def stub(self, name: str, body: str) -> None:
        (self.tmp / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.tmp / name).chmod(0o755)

    def started(self) -> tuple[str, str]:
        """What a command started with the stubs on PATH logs, and what the launch prints."""
        log, err = self.tmp / "log", io.StringIO()
        with (
            mock.patch.dict(os.environ, {"PATH": f"{self.tmp}:{os.environ['PATH']}"}),
            log.open("w") as f,
            contextlib.redirect_stderr(err),
        ):
            pid = detach.start(["bash", "-c", "echo ran $$"], f)
        for _ in range(50):
            if f"ran {pid}" in log.read_text():
                break
            time.sleep(0.1)
        self.assertIn(f"ran {pid}\n", log.read_text())
        return log.read_text(), err.getvalue()

    def test_a_scope_is_used_only_when_the_users_manager_outlives_a_logout(self) -> None:
        run = 'while [ "$1" != -- ]; do shift; done; shift; echo SCOPED >&2; exec "$@"'
        self.stub("systemd-run", f'[ "$1" = --help ] && exit; {run}')
        for linger, scoped in (("yes", True), ("no", False)):
            self.stub("loginctl", f"echo {linger}")
            log, err = self.started()
            self.assertEqual(("SCOPED" in log, "without a systemd scope" in err), (scoped, not scoped))

    def test_a_scope_that_cannot_be_made_falls_back_and_logs_why(self) -> None:
        self.stub("loginctl", "echo yes")
        self.stub("systemd-run", "echo no bus >&2; exit 1")
        log, err = self.started()
        self.assertIn("no bus", log)
        self.assertIn("without a systemd scope", err)

    def test_expansion_is_turned_off_where_systemd_has_the_option(self) -> None:
        with mock.patch.object(detach, "_ask", lambda *cmd: "yes" if cmd[0] == "loginctl" else detach.VERBATIM):
            self.assertIn(detach.VERBATIM, detach._scope())
        with mock.patch.object(detach, "_ask", lambda *cmd: "yes" if cmd[0] == "loginctl" else ""):
            self.assertEqual(detach._scope(), [*detach.SCOPE, "--"])

    def test_a_command_that_does_not_start_is_an_error(self) -> None:
        with mock.patch.object(detach, "_LAUNCH", "exit 1"), self.assertRaises(ChildProcessError):
            detach.start(["true"])

    def test_the_runtime_dir_is_filled_in_only_when_unset(self) -> None:
        with mock.patch.object(detach.Path, "is_dir", return_value=True):
            with mock.patch.dict(os.environ):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                self.assertEqual(detach._env()["XDG_RUNTIME_DIR"], f"/run/user/{os.getuid()}")
            with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/x"}):
                self.assertEqual(detach._env()["XDG_RUNTIME_DIR"], "/x")


if __name__ == "__main__":
    unittest.main()
