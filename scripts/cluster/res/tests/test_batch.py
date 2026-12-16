"""`pls run --jobs`: job files, the options every job shares, and the per-card workers."""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch
import leases as ls

# stands in for evaluate.py: logs its argv, fails when an argument contains "bad", loses its login on "lost"
FAKE = """import json, sys
print(json.dumps(sys.argv[1:]))
sys.exit(255 if any("lost" in a for a in sys.argv) else 1 if any("bad" in a for a in sys.argv) else 0)
"""


class JobFileTest(unittest.TestCase):
    def write(self, text: str) -> str:
        path = Path(tempfile.mkdtemp()) / "jobs.json"
        path.write_text(text)
        return str(path)

    def test_an_array_and_json_lines_read_the_same(self) -> None:
        entries = [{"id": "a", "args": ["--rate", 12.5], "checkpoint": {"CKPT": "e/p/r"}}, {"id": "b"}]
        for text in (json.dumps(entries), "\n".join(json.dumps(e) for e in entries)):
            jobs = batch.load_jobs(self.write(text))
            self.assertEqual([(j.id, j.args, j.checkpoint) for j in jobs],
                             [("a", ["--rate", "12.5"], {"CKPT": "e/p/r"}), ("b", [], {})])  # fmt: skip

    def test_bad_entries_are_refused(self) -> None:
        for entries in (
            [{"id": "a"}, {"id": "a"}],
            [{"id": "../x"}],
            [{"id": "a", "task": "t"}],
            [{"id": "a", "args": "x"}],
        ):
            with self.assertRaises(SystemExit):
                batch.load_jobs(self.write(json.dumps(entries)))


class DrainTest(unittest.TestCase):
    def test_an_empty_drain_file_drains_every_card_and_a_list_only_those(self) -> None:
        out = Path(tempfile.mkdtemp())
        self.assertFalse(batch.draining(out, "L1"))
        (out / "DRAIN").touch()
        self.assertTrue(batch.draining(out, "L1"))
        (out / "DRAIN").write_text("L2\nL3\n")
        self.assertEqual([batch.draining(out, x) for x in ("L1", "L2", "L3")], [False, True, True])


class ArgvTest(unittest.TestCase):
    def test_the_batch_options_are_not_passed_to_jobs(self) -> None:
        argv = ["--holder", "B", "--lease", "a,b", "--jobs", "j", "--out=o", "--wt", "legacy", "--cmd"]
        self.assertEqual(batch.shared_options(argv), ["--holder", "B", "--wt", "legacy", "--cmd"])

    def test_a_job_runs_on_its_lease_with_its_checkpoints_and_args_last(self) -> None:
        job = batch.Job("x", ["--measure", "kick"], {"CKPT": "e/p/r"}, {"A": "1"})
        argv = batch.job_argv(job, "L1", ["--holder", "B"], "s.py", ["--checkpoint", "{CKPT}"])
        self.assertEqual(argv[2:], ["--holder", "B", "--lease", "L1", "--checkpoint", "CKPT=e/p/r", "--env", "A=1",
                                    "s.py", "--", "--checkpoint", "{CKPT}", "--measure", "kick"])  # fmt: skip


class RunBatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        fake = self.dir / "fake_evaluate.py"
        fake.write_text(FAKE)
        self.patch = mock.patch.object(batch, "EVALUATE", fake)
        self.patch.start()
        self.store = mock.patch.object(ls, "STORE", self.dir / "state" / "leases.json")
        self.store.start()
        self.out = self.dir / "out"

    def tearDown(self) -> None:
        self.store.stop()
        self.patch.stop()

    def seed(self, lease_id: str, **kw: object) -> None:
        with ls.locked_store() as leases:
            leases.append(
                ls.Lease(id=lease_id, key=f"k{lease_id}", card=f"box:{lease_id}", report="p/box", holder="B", **kw)
            )

    def test_the_batch_marks_its_leases_while_it_runs(self) -> None:
        self.seed("L1")
        seen = self.dir / "seen"
        (self.dir / "fake_evaluate.py").write_text(
            f"import pathlib, shutil\nshutil.copy({str(ls.STORE)!r}, {str(seen)!r})\n"
        )
        self.assertEqual(self.run_jobs(["j1"], ["L1"]), 0)
        self.assertEqual(json.loads(seen.read_text())[0]["batch_pid"], os.getpid())
        with ls.locked_store() as leases:
            self.assertEqual(leases[0].batch_pid, 0, "the mark ends with the batch")

    def test_a_second_batch_on_a_lease_is_refused(self) -> None:
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--jobs"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        self.seed("L1", batch_pid=other.pid)
        with self.assertRaises(SystemExit) as ctx:
            self.run_jobs(["j1"], ["L1"])
        self.assertIn("L1", str(ctx.exception.code))
        self.assertFalse(self.out.exists(), "nothing started")

    def run_jobs(self, ids: list[str], leases: list[str]) -> int:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps({"id": i, "args": [f"--tag={i}"]}) for i in ids))
        with contextlib.redirect_stderr(io.StringIO()):
            return batch.run_batch(["--holder", "B"], leases, str(jobs), str(self.out), "s.py", [])

    def status(self, job: str) -> str:
        return (self.out / f"{job}.status").read_text().strip()

    def test_every_job_runs_once_with_a_log_and_status(self) -> None:
        self.assertEqual(self.run_jobs(["j1", "j2", "j3"], ["L1", "L2"]), 0)
        self.assertEqual([self.status(j) for j in ("j1", "j2", "j3")], ["ok"] * 3)
        logged = json.loads((self.out / "j2.log").read_text())
        self.assertIn("--tag=j2", logged)
        self.assertIn(logged[logged.index("--lease") + 1], ("L1", "L2"))

    def test_a_detached_batch_polls_each_job(self) -> None:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text(json.dumps({"id": "j1"}))
        with contextlib.redirect_stderr(io.StringIO()):
            rc = batch.run_batch(["--holder", "B", "--detach"], ["L1"], str(jobs), str(self.out), "s.py", [], True)
        self.assertEqual(rc, 0)
        logged = json.loads((self.out / "j1.log").read_text())
        self.assertIn("--poll", logged[: logged.index("--")])
        self.assertNotIn("--detach", logged, "a job itself is never left detached")

    def test_a_detached_job_that_lost_its_login_stops_its_cards_worker(self) -> None:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps({"id": i, "args": [f"--tag={i}"]}) for i in ("lost1", "j2")))
        with contextlib.redirect_stderr(io.StringIO()):
            rc = batch.run_batch(["--holder", "B"], ["L1"], str(jobs), str(self.out), "s.py", [], True)
        self.assertEqual(rc, 1)
        self.assertEqual(self.status("lost1"), "failed rc=255")
        self.assertFalse((self.out / "j2.status").exists(), "no job lands on a card its last run may still hold")

    def test_a_rerun_runs_only_what_is_not_ok(self) -> None:
        self.assertEqual(self.run_jobs(["j1", "bad1"], ["L1"]), 1)
        self.assertEqual((self.status("j1"), self.status("bad1")), ("ok", "failed rc=1"))
        (self.out / "j1.log").write_text("kept")
        self.run_jobs(["j1", "bad1"], ["L1"])
        self.assertEqual((self.out / "j1.log").read_text(), "kept", "an ok job is not run again")

    def test_a_sigint_to_the_batch_gives_a_running_job_exactly_one_signal(self) -> None:
        signals = self.dir / "signals"
        started = self.dir / "started"
        (self.dir / "fake_evaluate.py").write_text(f"""import pathlib, signal, sys, time
def note(signum, _frame):
    with open({str(signals)!r}, "a") as f:
        f.write(signal.Signals(signum).name + "\\n")
signal.signal(signal.SIGINT, note)
signal.signal(signal.SIGTERM, note)
pathlib.Path({str(started)!r}).touch()
end = time.time() + 20
while time.time() < end and not pathlib.Path({str(signals)!r}).exists():
    time.sleep(0.05)
time.sleep(1.0)  # a second signal would land here, during cleanup
sys.exit(1)
""")

        jobs = self.dir / "jobs.jsonl"
        jobs.write_text(json.dumps({"id": "j1"}))
        res_dir = str(Path(batch.__file__).parent)
        driver = (  # the batch as a terminal's foreground job: its own process group, the stand-in as its runner
            f"import sys; sys.path.insert(0, {res_dir!r}); import batch, pathlib; "
            f"batch.EVALUATE = pathlib.Path({str(self.dir / 'fake_evaluate.py')!r}); "
            f"sys.exit(batch.run_batch([], ['L1'], {str(jobs)!r}, {str(self.out)!r}, 's.py', []))"
        )
        proc = subprocess.Popen([sys.executable, "-c", driver], start_new_session=True, stderr=subprocess.DEVNULL)
        try:
            end = time.time() + 20
            while not started.exists() and time.time() < end:
                time.sleep(0.05)
            os.killpg(proc.pid, signal.SIGINT)  # what a terminal Ctrl-C does: the whole foreground group
            self.assertEqual(proc.wait(timeout=30), 1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        self.assertEqual(signals.read_text().split(), ["SIGTERM"])
        self.assertEqual(self.status("j1"), "stopped")

    def test_a_card_failing_three_jobs_in_a_row_stops_taking_jobs(self) -> None:
        self.assertEqual(self.run_jobs(["bad1", "bad2", "bad3", "j4"], ["L1"]), 1)
        self.assertFalse((self.out / "j4.status").exists(), "the broken card's worker stopped before j4")

    def test_the_job_file_is_read_again_before_each_pick(self) -> None:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps({"id": i}) for i in ("j1", "j2", "j3")))
        (self.dir / "fake_evaluate.py").write_text(  # the first job reorders the rest and drops j3
            f"import json, pathlib\np = pathlib.Path({str(jobs)!r})\n"
            "if 'j3' in p.read_text():\n"
            "    p.write_text('\\n'.join(json.dumps({'id': i}) for i in ('j1', 'j4', 'j2')))\n"
        )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(batch.run_batch(["--holder", "B"], ["L1"], str(jobs), str(self.out), "s.py", []), 0)
        ran = sorted(self.out.glob("*.status"), key=lambda p: p.stat().st_mtime_ns)
        self.assertEqual([p.stem for p in ran], ["j1", "j4", "j2"])

    def test_an_empty_read_mid_save_keeps_the_list_and_a_dropped_failure_still_fails_the_batch(self) -> None:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps({"id": i, "args": [i]}) for i in ("bad1", "j2", "j3")))
        (self.dir / "fake_evaluate.py").write_text(  # bad1 empties the file, as an editor's save may for a moment
            f"import pathlib, sys\nif 'bad1' in sys.argv:\n    pathlib.Path({str(jobs)!r}).write_text('')\n"
            "    sys.exit(1)\n"
        )
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = batch.run_batch(["--holder", "B"], ["L1"], str(jobs), str(self.out), "s.py", [])
        self.assertEqual((self.status("j2"), self.status("j3")), ("ok", "ok"), "the last good list ran on")
        self.assertIn("reads empty", err.getvalue())
        self.assertEqual(rc, 1, "bad1 failed, though the file no longer lists it")
        self.assertIn("not ok: bad1", err.getvalue())

    def test_a_card_whose_run_may_still_hold_it_stays_marked(self) -> None:
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text(json.dumps({"id": "lost1", "args": ["--lost"]}))
        with mock.patch.object(batch, "_mark_leases") as mark, contextlib.redirect_stderr(io.StringIO()):
            batch.run_batch(["--holder", "B"], ["L1"], str(jobs), str(self.out), "s.py", [], True)
        cleared = [c.args[0] for c in mark.call_args_list if c.args[1] == 0]
        self.assertEqual(cleared, [["L1"]], "its worker leaves the mark; only the batch's end clears it")

    def test_a_drain_file_stops_new_jobs_on_the_cards_it_names(self) -> None:
        self.seed("L1")
        jobs = self.dir / "jobs.jsonl"
        jobs.write_text("\n".join(json.dumps({"id": i}) for i in ("j1", "j2", "j3")))
        (self.dir / "fake_evaluate.py").write_text(
            f"import pathlib\npathlib.Path({str(self.out / 'DRAIN')!r}).write_text('L1\\n')\n"
        )
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = batch.run_batch(["--holder", "B"], ["L1"], str(jobs), str(self.out), "s.py", [])
        self.assertEqual((rc, self.status("j1")), (1, "ok"))
        self.assertFalse((self.out / "j2.status").exists(), "a drained card takes no new job")
        self.assertIn("DRAIN", err.getvalue())
        with ls.locked_store() as leases:
            self.assertEqual(leases[0].batch_pid, 0, "a drained card leaves the batch")
        with self.assertRaises(SystemExit) as ctx:
            self.run_jobs(["j1", "j2"], ["L1"])
        self.assertIn("DRAIN", str(ctx.exception.code))
        (self.out / "DRAIN").write_text("L9\n")
        with self.assertRaises(SystemExit):
            self.run_jobs(["j2"], ["L1"])  # any DRAIN refuses a rerun
        (self.out / "DRAIN").unlink()
        (self.dir / "fake_evaluate.py").write_text(FAKE)
        self.assertEqual(self.run_jobs(["j1", "j2", "j3"], ["L1"]), 0)


if __name__ == "__main__":
    unittest.main()
