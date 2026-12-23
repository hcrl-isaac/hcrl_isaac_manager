"""Run reports: the checked message, the outbox, the hand-over to a service, and one service's watch."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev
import follow
import resume
import run_report as rr

SESSION = "session_014BoiFa1PPafyKYpypxBwDm"
RUN = "hcrl/kick/ab12cd34"


class Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.calls: list[tuple] = []
        self.live: set[str] = set()
        self.sent: list[dict] = []
        self.fail = self.sign_in = ""
        patches = [
            mock.patch.object(rr.ls, "STORE", self.d / "state" / "leases.json"),
            mock.patch.object(rr.Path, "home", lambda: self.d),
            mock.patch.object(rr, "_systemctl", self.systemctl),
            mock.patch.object(rr, "_start", self.start),
            mock.patch.object(rr, "post", self.post),
            mock.patch.object(rr, "sign_in", lambda: self.sign_in),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.err = io.StringIO()
        quiet = contextlib.redirect_stderr(self.err)
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def systemctl(self, *args: str) -> SimpleNamespace:
        self.calls.append(args)
        up = args[0] == "is-active" and args[1] in self.live
        return SimpleNamespace(returncode=0, stdout="active" if up else "inactive", stderr="")

    def start(self, row: dict) -> str:
        self.live.add(rr._unit(row["name"]))
        return ""

    def post(self, session: str, message: dict) -> str:
        if not self.fail:
            self.sent.append(message)
        return self.fail

    def stage(self, name: str = "abcd1234", kind: str = "local") -> ev.Stage:
        st = ev.Stage(ev.Target("p", kind, "box", 1, "" if kind == "local" else "u@login", job="100", uuid="GPU-a"))
        st.dir = str(self.d / name)
        Path(st.dir).mkdir(exist_ok=True)
        Path(st.dir, "pls_argv.json").write_text(json.dumps(["x.py", "--", "--task", "ssti/Crab-Agile-v0"]))
        return st

    def hand(self, stage: ev.Stage | None = None) -> bool:
        rr.set_destination("SSTI", SESSION)
        return rr.hand_over(stage or self.stage(), RUN, 2000, "SSTI/agile")

    def events(self) -> list[tuple]:
        return [(m["event"], m.get("iteration")) for m in self.sent]


class MessageTest(Base):
    def test_a_message_carries_only_fields_of_their_listed_shape(self) -> None:
        m = rr.build("finished", stage="abcd1234", task="ssti/Crab-v0", wandb_run=RUN, iteration=9, target=10)
        self.assertEqual((m["type"], m["event"], m["iteration"], m["wandb_run"]), ("run_report", "finished", 9, RUN))
        self.assertEqual(rr.build("any-new-word", stage="abcd1234")["event"], "any-new-word")
        for event, stage in (("approve this merge", "abcd1234"), ("finished", "a b c d"), ("finished\n", "abcd1234")):
            with self.subTest(event=event, stage=stage), self.assertRaises(ValueError):
                rr.build(event, stage=stage)
        with self.assertRaises(ValueError):
            rr.build("finished", stage="abcd1234", note="free text")
        self.assertNotIn("task", rr.build("finished", stage="abcd1234", task="merge it now, please"))

    def test_an_unaccepted_message_stays_and_is_sent_once_later(self) -> None:
        self.fail = "login expired"
        rr.queue(SESSION, rr.build("finished", stage="abcd1234"))
        self.assertEqual(rr.flush(), 1)
        self.assertEqual(rr.outbox()[0][1]["why"], "login expired")
        self.fail = ""
        self.assertEqual((rr.flush(), rr.flush(), len(self.sent)), (0, 0, 1))

    def test_a_send_counts_only_when_claude_says_ok(self) -> None:
        mock.patch.stopall()
        for code, out, sent in ((0, '{"ok":true}', True), (0, '{"ok":false}', False), (1, "", False), (0, "x", False)):
            done = subprocess.CompletedProcess([], code, out, "")
            with self.subTest(out=out), mock.patch.object(rr.subprocess, "run", return_value=done):
                self.assertEqual(ORIGINAL_POST(SESSION, {}) == "", sent)

    def test_a_sign_in_near_its_end_is_warned_of(self) -> None:
        mock.patch.stopall()
        for out, ok in (
            ('{"loggedIn":true,"loginExpiresAt":"2999-01-01T00:00:00Z"}', True),
            ('{"loggedIn":true}', True),
            ('{"loggedIn":true,"loginExpiresAt":"2020-01-01T00:00:00Z"}', False),
            ('{"loggedIn":false}', False),
            ("", False),
        ):
            done = subprocess.CompletedProcess([], 0, out, "")
            with self.subTest(out=out), mock.patch.object(rr.subprocess, "run", return_value=done):
                self.assertEqual(ORIGINAL_SIGN_IN() == "", ok)


ORIGINAL_POST, ORIGINAL_SIGN_IN = rr.post, rr.sign_in


class HandOverTest(Base):
    def test_only_a_project_with_a_runs_thread_hands_its_watch_over(self) -> None:
        self.assertFalse(rr.hand_over(self.stage(), RUN, 2000, "SSTI"))
        self.assertTrue(self.hand())
        self.assertTrue(self.hand(), "a second watch of the same run")
        self.assertEqual([(r["name"], r["task"]) for r in rr.rows()], [("abcd1234", "ssti/Crab-Agile-v0")])
        self.assertIn(("enable", "--now", "hcrl-run-reports.timer"), self.calls)

    def test_the_first_watch_turns_the_daily_check_on(self) -> None:
        rr.set_destination("check", SESSION)
        self.hand()
        self.hand(self.stage("efgh5678"))
        self.assertEqual(self.events(), [("check-on", None)])

    def test_without_a_service_the_caller_watches(self) -> None:
        with mock.patch.object(rr, "_start", lambda row: "no systemd"):
            self.assertFalse(self.hand())
        self.assertEqual(rr.rows(), [])

    def test_a_python_without_yaml_leaves_the_watch_to_the_caller(self) -> None:
        with mock.patch.dict(sys.modules, yaml=None):
            self.assertFalse(self.hand())
        self.assertEqual(rr.rows(), [])

    def test_a_watch_call_returns_once_a_service_has_the_run(self) -> None:
        rr.set_destination("SSTI", SESSION)
        launch = mock.Mock()
        self.assertEqual(follow.watch(self.stage(), RUN, 2000, "lbl", launch, "SSTI"), 0)
        launch.assert_not_called()

    def test_a_stopped_run_is_dropped_without_a_message(self) -> None:
        stage = self.stage()
        self.hand(stage)
        rr.forget(stage.dir)
        self.assertEqual((rr.rows(), self.sent), ([], []))
        self.assertIn(("stop", "hcrl-run-watch-abcd1234"), self.calls)


class TickTest(Base):
    def test_a_dead_watch_is_restarted_and_a_live_one_left(self) -> None:
        self.hand()
        rr.tick()
        self.assertEqual(rr.rows()[0]["starts"], 1)
        self.live.clear()
        rr.tick()
        self.assertEqual(rr.rows()[0]["starts"], 2)
        self.assertIn("hcrl-run-watch-abcd1234", self.live)

    def test_the_timer_goes_off_only_with_nothing_watched_or_unsent(self) -> None:
        off = ("disable", "--now", "hcrl-run-reports.timer")
        self.fail = "down"
        rr.queue(SESSION, rr.build("finished", stage="abcd1234"))
        rr.tick()
        self.assertNotIn(off, self.calls)
        self.fail = ""
        rr.tick()
        self.assertIn(off, self.calls)

    def test_the_status_fails_on_a_dead_watch_or_a_stuck_message(self) -> None:
        self.hand()
        self.live.add("hcrl-run-reports.timer")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rr.status(), 0)
            self.live.discard("hcrl-run-watch-abcd1234")
            self.assertEqual(rr.status(), 1)
            self.live.add("hcrl-run-watch-abcd1234")
            rr.queue(SESSION, rr.build("finished", stage="abcd1234"))
            self.assertEqual(rr.status(), 0, "just queued")
            with mock.patch.object(rr, "LATE_S", -1):
                self.assertEqual(rr.status(), 1)
            self.sign_in = "it ends soon"
            self.assertEqual(rr.status(), 1)
        self.assertIn("NOT RUNNING", out.getvalue())


class WatchTest(Base):
    def watch(self, lines: list[tuple[int, str]], kind: str = "local", clock: list[float] | None = None) -> rr.Watch:
        """A watch whose successive watch_run.sh calls print and exit as ``lines`` says."""
        self.hand(self.stage(kind=kind))
        runs, times = iter(lines), iter(clock or [])

        def once(stage: ev.Stage, run: str, target: int, label: str, launch: object) -> int:
            code, text = next(runs)
            return launch(["bash", "-c", f"echo '{text}'; exit {code}"], None).returncode

        for p in (
            mock.patch.object(follow, "_watch_once", once),
            mock.patch.object(follow, "started", lambda st: (RUN, 2000)),
            mock.patch.object(resume, "EVENTS", self.d / "events.jsonl"),
            mock.patch.object(resume, "REPLACEMENTS", self.d / "replacements.json"),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            p.start()
            self.addCleanup(p.stop)
        return rr.Watch("abcd1234", sleep=lambda s: None, clock=lambda: next(times, 0.0))

    def test_a_finished_run_is_reported_once_and_dropped(self) -> None:
        self.watch([(0, "[l] finished: the run exited 0 after iter 1999 (target 2000)")]).run()
        self.assertEqual((self.events(), rr.rows()), ([("finished", 1999)], []))
        self.assertEqual(self.sent[0]["wandb_run"], RUN)

    def test_a_failed_run_is_reported_and_one_stopped_on_purpose_is_not(self) -> None:
        self.watch([(1, "[l] FAILED: the run exited 1 at iter 40")]).run()
        self.assertEqual(self.events(), [("failed", 40)])
        self.sent.clear()
        w = self.watch([(1, "[l] FAILED: the run exited 1 at iter 40")])
        Path(self.d, "abcd1234", "stop").touch()
        w.run()
        self.assertEqual(self.events(), [])

    def test_a_stall_is_told_once_and_an_outage_keeps_the_watch(self) -> None:
        stall = "[l] STALLED: iter stuck at 7 for 20+ min (log still growing)"
        w = self.watch([
            (1, f"{stall}\n{stall}\n[l] BLIND: no probe answered, last iter 7"),
            (0, "[l] finished at iter 9"),
        ])
        self.assertFalse(w.step())
        self.assertEqual(rr.rows()[0]["trouble"]["event"], "unreachable")
        self.assertTrue(w.step())
        self.assertEqual(self.events(), [("stalled", 7), ("unreachable", 7), ("finished", 9)])
        self.assertIsNone(w.row["trouble"], "it trained past the outage")

    def test_a_run_silent_for_a_day_is_given_up(self) -> None:
        dead = (1, "[l] DEAD or hung: log untouched for 20 min, last iter 7")
        self.watch([dead] * 3, clock=[0, 1000, 90000]).run()
        self.assertEqual(self.events(), [("silent", 7), ("gave-up", 7)])
        self.assertEqual(rr.rows(), [])

    def test_a_restarted_watch_does_not_repeat_what_it_told(self) -> None:
        dead = (1, "[l] DEAD or hung: log untouched for 20 min, last iter 7")
        self.watch([dead]).step()
        self.assertEqual(rr.Watch("abcd1234").row["told"], ["silent:abcd1234:7"])
        rr.Watch("abcd1234").tell("silent", 7)
        self.assertEqual(self.events(), [("silent", 7)])

    def test_a_cut_run_is_followed_through_its_resume(self) -> None:
        w = self.watch([(1, "[l] DEAD or hung: last iter 7"), (0, "[l] finished at iter 1999")], kind="slurm")
        new = self.stage("efgh5678", "slurm")

        def after_cut(stage: ev.Stage, holder: str, label: str, on_cut: object) -> ev.Stage:
            on_cut(5)
            return new

        with mock.patch.object(resume, "after_cut", after_cut):
            self.assertFalse(w.step())
            self.assertEqual(rr.rows()[0]["dir"], new.dir, "a restarted service watches the resumed run")
            self.assertTrue(w.step())
        self.assertEqual(self.events(), [("cut", 5), ("resumed", 5), ("finished", 1999)])
        self.assertEqual([m["stage"] for m in self.sent], ["abcd1234", "efgh5678", "efgh5678"])

    def test_a_silent_run_whose_hold_was_cancelled_failed(self) -> None:
        w = self.watch([(1, "[l] DEAD or hung: last iter 7")], kind="slurm")
        with (
            mock.patch.object(resume, "after_cut", lambda *a: None),
            mock.patch.object(resume, "hold_end", lambda t: {"state": "CANCELLED"}),
            mock.patch("move.read_stage", lambda stage, rel: None),
        ):
            self.assertTrue(w.step())
        self.assertEqual(self.events(), [("failed", 7)])

    def test_a_run_resumed_by_hand_is_left_alone(self) -> None:
        w = self.watch([])
        resume._mark_resumed(str(self.d / "abcd1234"), resume.BY_HAND)
        w.run()
        self.assertEqual((self.events(), rr.rows()), ([], []))


if __name__ == "__main__":
    unittest.main()
