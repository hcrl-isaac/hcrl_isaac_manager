"""`detach.start`: the started process survives a kill of everything its launcher left behind."""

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
        detach._scope.cache_clear()
        self.addCleanup(detach._scope.cache_clear)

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
        with log.open("w") as f:
            pid = detach.start(["bash", "-c", 'echo "$$ $1"; echo err >&2', "_", "a b $$ ${HOME}"], f)
        for _ in range(50):
            if "err" in log.read_text():
                break
            time.sleep(0.1)
        self.assertEqual(log.read_text(), f"{pid} a b $$ ${{HOME}}\nerr\n")

    def test_it_gets_its_own_scope_only_where_systemd_starts_one(self) -> None:
        stub = self.tmp / "systemd-run"
        with mock.patch.dict(os.environ, {"PATH": f"{self.tmp}:{os.environ['PATH']}"}):
            for body, prefix in (
                ("exit 1", []),
                ("exit 0", [*detach.SCOPE, detach.VERBATIM, "--"]),
                (f'case "$*" in *{detach.VERBATIM}*) exit 1;; esac', [*detach.SCOPE, "--"]),
            ):
                stub.write_text(f"#!/bin/sh\n{body}\n")
                stub.chmod(0o755)
                detach._scope.cache_clear()
                self.assertEqual(detach._scope(), prefix)


if __name__ == "__main__":
    unittest.main()
