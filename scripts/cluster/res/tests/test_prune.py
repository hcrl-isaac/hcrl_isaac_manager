"""prune.py on real dirs: what a finished run loses, what it keeps, and what an unfinished one protects."""

import contextlib
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

RES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RES))
import evaluate as ev
import leases as ls
import prune

OLD = time.time() - (prune.KEEP_DAYS + 1) * 86400
RUN, OTHER = "0123abcd", "4567cdef"


class Dirs(unittest.TestCase):
    """A ``res-eval`` dir and the runs and snapshots in it."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.addCleanup(subprocess.run, ["chmod", "-R", "u+w", str(self.tmp)])
        self.root = self.tmp / "res-eval"
        self.root.mkdir()
        self.home = self.tmp / "home"
        self.home.mkdir()
        env = mock.patch.dict(os.environ, HOME=str(self.home))
        env.start()
        self.addCleanup(env.stop)

    def keep_host(self, *names: str) -> None:
        (self.home / prune.KEEP_HOSTS).write_text("".join(f"{name}\n" for name in names))

    def write(self, rel: str, text: str = "x") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def run_dirs(self, name: str, code: str = "") -> None:
        """A finished run: its stage, and a work dir with a download, its own checkpoint and a result."""
        for rel in (f"{name}/log", f"{name}/ckpt/A/model_5.pt", f"work/{name}/results/summary.json",
                    f"work/{name}/logs/rsl_rl/exp/models/ab12/model_9.pt",
                    f"work/{name}/logs/rsl_rl/exp/run/model_100.pt"):  # fmt: skip
            self.write(rel)
        if code:
            (self.root / name / "resources").mkdir()
            (self.root / name / "resources" / "robot_rl").symlink_to(self.root / "code" / code)

    def snapshot(self, name: str, like: str = "") -> Path:
        """A read-only snapshot, its file hardlinked from the snapshot ``like``."""
        snap = self.root / "code" / name
        snap.mkdir(parents=True)
        if like:
            os.link(self.root / "code" / like / "mod.py", snap / "mod.py")
        else:
            (snap / "mod.py").write_text("x")
        (snap / ".complete").touch()
        subprocess.run(["chmod", "-R", "a-w", str(snap)], check=True)
        return snap

    def age(self) -> None:
        """Make everything so far older than the retention."""
        for path in prune.entries(self.root):
            os.utime(path, (OLD, OLD), follow_symlinks=False)

    def assert_kept(self, name: str) -> None:
        self.assertTrue((self.root / name / "log").exists())
        self.assertTrue((self.root / f"work/{name}/logs/rsl_rl/exp/models/ab12/model_9.pt").exists())


class PruneTest(Dirs):
    def prune(self, *argv: str, code: int = 0) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(prune.main([str(self.root), *argv]), code, out.getvalue())
        return out.getvalue()

    def test_a_finished_run_loses_its_stage_and_downloads_and_keeps_its_outputs(self) -> None:
        self.run_dirs(RUN)
        self.age()
        self.prune()
        self.assertFalse((self.root / RUN).exists())
        work = self.root / "work" / RUN
        self.assertFalse((work / "logs/rsl_rl/exp/models/ab12/model_9.pt").exists())
        self.assertTrue((work / "logs/rsl_rl/exp/run/model_100.pt").exists(), "its own checkpoint")
        self.assertTrue((work / "results/summary.json").exists())

    def test_a_recent_write_in_either_dir_keeps_both(self) -> None:
        self.run_dirs(RUN)
        self.run_dirs(OTHER)
        self.age()
        self.write(f"work/{RUN}/logs/deep/new.txt")
        self.write(f"{OTHER}/log")
        self.prune()
        self.assert_kept(RUN)
        self.assert_kept(OTHER)

    def test_a_leased_run_is_kept(self) -> None:
        self.run_dirs(RUN)
        self.age()
        self.prune("--leased", f"{OTHER},{RUN}")
        self.assert_kept(RUN)

    def test_a_silent_run_with_a_process_is_kept(self) -> None:
        self.run_dirs(RUN)
        self.age()
        proc = subprocess.Popen(["sleep", "60"], cwd=self.root / "work" / RUN)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        self.prune()
        self.assert_kept(RUN)

    def test_only_unused_snapshots_go(self) -> None:
        self.snapshot("robot_rl-gone")
        kept = self.snapshot("robot_rl-linked", like="robot_rl-gone")
        self.snapshot("robot_rl-named")
        reused = self.snapshot("robot_rl-reused")
        self.run_dirs(RUN, code="robot_rl-gone")
        self.run_dirs(OTHER, code="robot_rl-linked")
        self.write("evals/run.sh", f"python {self.root}/code/robot_rl-named/mod.py")
        self.write("code/robot_rl-new.partial.a1b2c3/mod.py")
        self.age()
        self.write(f"{OTHER}/log")
        (reused / ".complete").touch()
        self.prune()
        left = sorted(p.name for p in (self.root / "code").iterdir())
        self.assertEqual(left, ["robot_rl-linked", "robot_rl-named", "robot_rl-reused"])
        self.assertEqual((kept / "mod.py").stat().st_mode & 0o222, 0, "a shared file stays read-only")

    def test_a_snapshot_taken_during_the_prune_is_put_back(self) -> None:
        snap = self.snapshot("robot_rl-a")
        self.age()
        rename = Path.rename

        def taken(path: Path, to: Path) -> Path:
            if path == snap:
                (path / ".complete").touch()
            return rename(path, to)

        with mock.patch.object(Path, "rename", taken):
            self.prune()
        self.assertTrue((snap / "mod.py").exists())

    def test_what_an_interrupted_prune_left_goes(self) -> None:
        self.write(f"code/{prune.DOOMED}robot_rl-a/mod.py")
        self.prune()
        self.assertEqual(list((self.root / "code").iterdir()), [])

    def test_other_names_stay(self) -> None:
        for rel in (
            "cache/box-gpu0/x",
            "artifacts/motion_datasets.set/v0/clip.npz",
            f"artifacts/motion_datasets.set/{RUN}/model_1.pt",
            "venvs/v/x",
            "evals/x.json",
            "work/notes/logs/models/model_1.pt",
        ):
            self.write(rel)
        self.age()
        self.assertEqual(self.prune(), "")

    def test_artifacts_a_removed_stage_links_to_stay(self) -> None:
        data = self.write("artifacts/motion_datasets.set/v0/clip.npz")
        self.run_dirs(RUN)
        (self.root / RUN / "data").symlink_to(data.parent)
        self.age()
        self.prune()
        self.assertFalse((self.root / RUN).exists())
        self.assertTrue(data.exists())

    def test_nothing_goes_on_a_listed_host(self) -> None:
        self.snapshot("robot_rl-a")
        self.write(f"code/{prune.DOOMED}robot_rl-b/mod.py")
        self.run_dirs(RUN)
        self.age()
        before = sorted(prune.entries(self.root))
        self.keep_host("# kept whole", "other", "Kept-Box  # until checked")
        with mock.patch.object(socket, "gethostname", return_value="kept-box.example.edu"):
            self.assertIn("pruned nothing", self.prune("--force"))
        self.assertEqual(sorted(prune.entries(self.root)), before)
        with mock.patch.object(socket, "gethostname", return_value="kept-box2"):
            self.prune("--force")
        self.assertFalse((self.root / RUN).exists(), "only the listed host is kept")

    def test_a_host_list_it_cannot_read_keeps_everything(self) -> None:
        self.run_dirs(RUN)
        self.age()
        (self.home / prune.KEEP_HOSTS).mkdir()
        self.assertIn("could not read", self.prune("--force"))
        self.assert_kept(RUN)
        (self.home / prune.KEEP_HOSTS).rmdir()
        (self.home / prune.KEEP_HOSTS).symlink_to(self.tmp / "gone")
        self.assertIn("is a broken link", self.prune("--force"))
        self.assert_kept(RUN)
        shutil.rmtree(self.home)
        self.assertIn("no home dir", self.prune("--force"))
        self.assert_kept(RUN)

    def test_a_dry_run_deletes_nothing(self) -> None:
        self.snapshot("robot_rl-a")
        self.run_dirs(RUN)
        self.age()
        before = sorted(prune.entries(self.root))
        out = self.prune("--dry-run")
        self.assertEqual(out.count("would remove"), 3, out)
        self.assertEqual(sorted(prune.entries(self.root)), before)

    def test_a_log_on_a_full_disk_stops_nothing(self) -> None:
        self.snapshot("robot_rl-a")
        self.run_dirs(RUN)
        self.age()
        with open("/dev/full", "w") as full:
            subprocess.run([sys.executable, prune.__file__, str(self.root), "--force"], stdout=full, stderr=full)
        self.assertFalse((self.root / RUN).exists())
        self.assertEqual(list((self.root / "code").iterdir()), [])
        self.assertTrue((self.root / ".prune.last").exists())

    @unittest.skipIf(os.geteuid() == 0, "root reads every file")
    def test_an_unreadable_file_or_dir_keeps_the_snapshots_and_the_rest_goes(self) -> None:
        for rel, mode in (("artifacts/x/a.json", 0), ("artifacts/y", 0), (f"{OTHER}/tmp", 0o600)):
            with self.subTest(rel):
                self.snapshot("robot_rl-a")
                self.run_dirs(RUN)
                self.run_dirs(OTHER)
                path = self.root / rel
                self.write(rel if path.suffix else f"{rel}/b.json")
                self.age()
                path.chmod(mode)
                out = self.prune("--force", code=1)
                path.chmod(0o700)
                self.assertFalse((self.root / RUN).exists())
                self.assertEqual((self.root / OTHER).exists(), rel.startswith(OTHER), "part of it cannot be dated")
                self.assertTrue((self.root / "code/robot_rl-a/mod.py").exists())
                self.assertIn(f"could not read {path}", out)
                self.assertIn("kept every code snapshot", out)
                self.assertTrue((self.root / ".prune.last").exists())
                subprocess.run(["chmod", "-R", "u+w", str(self.root)], check=True)
                shutil.rmtree(self.root)

    def test_a_snapshot_it_cannot_check_does_not_stop_the_others(self) -> None:
        bad, _ = self.snapshot("robot_rl-a"), self.snapshot("robot_rl-b")
        self.age()
        rename = Path.rename

        def refused(path: Path, to: Path) -> Path:
            if path == bad:
                raise PermissionError(13, "Permission denied", str(path))
            return rename(path, to)

        with mock.patch.object(Path, "rename", refused):
            self.assertIn(f"could not check {bad}", self.prune(code=1))
        self.assertEqual([p.name for p in (self.root / "code").iterdir()], ["robot_rl-a"])

    def test_a_second_prune_within_a_day_needs_force(self) -> None:
        self.prune()
        self.run_dirs(RUN)
        self.age()
        (self.root / ".prune.last").touch()
        self.prune()
        self.assert_kept(RUN)
        self.prune("--force")
        self.assertFalse((self.root / RUN).exists())


class StartTest(Dirs):
    """evaluate.py starts prune.py detached through a stub ssh that runs here."""

    def setUp(self) -> None:
        super().setUp()
        self.ssh = self.tmp / "ssh"
        self.ssh.write_text('#!/usr/bin/env bash\nexec bash -c "${@: -1}"\n')
        self.ssh.chmod(0o755)
        for patch in (mock.patch.object(ev, "SSH", str(self.ssh)),
                      mock.patch.object(ls, "STORE", self.tmp / "leases.json")):  # fmt: skip
            patch.start()
            self.addCleanup(patch.stop)
        self.t = ev.Target(pool="p", kind="ssh", host="box", gpu=0, ssh="u@box", scratch=str(self.tmp))

    def start(self, **kw: bool) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            ev.prune_ssh_runs(self.t, **kw)

    def test_it_runs_on_the_box_and_spares_leased_runs(self) -> None:
        self.run_dirs(RUN)
        self.run_dirs(OTHER)
        self.age()
        with ls.locked_store() as leases:
            leases.append(ls.Lease(id="a", key="k", card="box:0", report="p", holder="me", stages=[f"/s/{OTHER}"]))
        self.start()
        deadline = time.time() + 30
        while not (self.root / ".prune.last").exists() and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse((self.root / RUN).exists(), (self.root / ".prune.log").read_text())
        self.assert_kept(OTHER)

    def test_a_launch_deletes_nothing_on_a_listed_host(self) -> None:
        self.run_dirs(RUN)
        self.age()
        self.keep_host(socket.gethostname())
        self.start(force=True)
        text, deadline = "", time.time() + 30
        while "pruned nothing" not in text and time.time() < deadline:
            time.sleep(0.05)
            log = self.root / ".prune.log"
            text = log.read_text() if log.exists() else ""
        self.assertIn("pruned nothing", text)
        self.assert_kept(RUN)

    def test_an_unreadable_lease_store_prunes_nothing(self) -> None:
        ls.STORE.write_text("{")
        with mock.patch.object(ev.subprocess, "run") as run:
            self.start()
        run.assert_not_called()

    def test_a_box_without_res_eval_is_left_alone(self) -> None:
        self.root.rmdir()
        self.start(force=True)
        self.assertFalse(self.root.exists())


if __name__ == "__main__":
    unittest.main()
