"""Auto-resume of a detached SLURM run its hold's end cut short."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev
import follow
import notify
import resume
from inventory import Pool
from probe import Card, Report

POOL = Pool("horizon", "slurm", {"login": "u@login"})


def _stage(job: str = "100", gpu: int = 2) -> ev.Stage:
    t = ev.Target("horizon", "slurm", "c101-001", gpu, "u@login", "/w", "/w/artifacts", job=job, uuid="GPU-a")
    st = ev.Stage(t)
    st.dir = "/w/artifacts/res-eval/abc"
    return st


NEW_LOG = "https://wandb.ai/e/p/runs/xyz Learning iteration 1460/2000"
ARGV = [
    "--holder",
    "Kick",
    "--wt",
    "kick",
    "--on",
    "horizon",
    "hcrl_isaaclab:scripts/train.py",
    "--",
    "--task",
    "T",
    "--seed",
    "3",
]


class VerdictTest(unittest.TestCase):
    def test_only_a_hold_that_ended_under_an_unfinished_run_is_a_cut(self) -> None:
        argv = json.dumps(ARGV)
        cases = [
            ({"status": None, "stop": None, "pls_argv.json": argv}, "TIMEOUT", "cut"),
            ({"status": None, "stop": None, "pls_argv.json": argv}, "NODE_FAIL", "cut"),
            ({"status": None, "stop": None, "pls_argv.json": argv}, "PREEMPTED", "cut"),
            ({"status": None, "stop": "1", "pls_argv.json": argv}, "TIMEOUT", "stopped on purpose"),
            ({"status": "0\n", "stop": None, "pls_argv.json": argv}, "TIMEOUT", "finished"),
            ({"status": "1", "stop": None, "pls_argv.json": argv}, "RUNNING", "not cut (hold RUNNING)"),
            ({"status": None, "stop": None, "pls_argv.json": argv}, "CANCELLED", "not cut (hold CANCELLED)"),
            ({"status": None, "stop": None, "pls_argv.json": None}, "TIMEOUT", "launched before --move"),
            (
                {"status": None, "stop": None, "pls_argv.json": json.dumps([*ARGV[:4], "--no-resume", *ARGV[4:]])},
                "TIMEOUT",
                "launched with --no-resume",
            ),
        ]
        for files, state, want in cases:
            with self.subTest(state=state, want=want):
                self.assertTrue(resume.verdict(files, state).startswith(want))


class StateTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for name, path in (("EVENTS", d / "events.jsonl"), ("REPLACEMENTS", d / "replacements.json")):
            p = mock.patch.object(resume, name, path)
            p.start()
            self.addCleanup(p.stop)
        self.d = d
        self.announced: list[tuple[str, str]] = []
        self.continued = ""  # the stage a test says already continues the cut run
        for obj, name, new in (
            (notify, "SENT", d / "announced.json"),
            (notify, "send", lambda project, body: self.announced.append((project, body)) or True),
            (notify, "owner", lambda st, holder: holder),
            (notify, "facts", lambda st: {}),
            (resume, "continued_by", lambda t, d, url: self.continued),
        ):
            p = mock.patch.object(obj, name, new)
            p.start()
            self.addCleanup(p.stop)

    def events(self) -> list[dict]:
        return [json.loads(x) for x in (self.d / "events.jsonl").read_text().splitlines()]


class ReplacementTest(StateTest):
    def test_the_first_cut_run_queues_one_hold_and_the_rest_share_it(self) -> None:
        calls = []

        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            if "start" in cmd:  # the hold's sbatch; cluster_dev_cmd's own workspace lookup runs too
                calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "[cluster_dev] Submitted sentinel job 105901.\n")

        rec = {"state": "TIMEOUT", "partition": "gpu", "timelimit": "2-00:00:00", "nodes": "c101-001"}
        with mock.patch.object(resume.subprocess, "run", run):
            first = resume.replacement(_stage().t, rec, "Kick")
            again = resume.replacement(_stage(gpu=3).t, rec, "Kick")
        self.assertEqual((first, again, len(calls)), ("105901", "105901", 1))
        self.assertIn("--partition", calls[0])
        self.assertEqual(calls[0][calls[0].index("--time") + 1], "2-00:00:00")
        self.assertEqual(self.events()[0]["kind"], "hold_queued")
        self.assertEqual(resume.owners("horizon"), {"105901": "Kick"}, "the hold it queued is the queuer's own")

    def test_bare_replacement_records_are_rekeyed_by_their_runs_holder(self) -> None:
        def row(job: str, holder: str, gpu: int) -> dict:  # a live pending row's shape (11-29 store)
            return {
                "holder": holder,
                "pool": "horizon",
                "host": "c122-022",
                "gpu": gpu,
                "job": job,
                "uuid": f"GPU-{gpu}",
            }

        resume.REPLACEMENTS.write_text(json.dumps({
            "holds": {"106404": "110615", "105796": "110315", "109491": "112569", "107936:Kick": "111313"},
            "pending": {"/w/a": row("106404", "Latent policy training", 1), "/w/b": row("106404", "Latent policy training", 2),
                        "/w/c": row("109491", "Latent policy training", 0), "/w/d": row("109491", "Baseline", 3)},
            "resumed": {},
        }))  # fmt: skip
        with mock.patch("sys.stderr") as err, resume._locked() as table:
            holds = dict(table["holds"])
        self.assertEqual(
            holds, {"106404:Latent policy training": "110615", "109491": "112569", "107936:Kick": "111313"}
        )
        self.assertIn("left unassigned", "".join(c.args[0] for c in err.write.call_args_list))

    def test_another_holders_cut_runs_on_the_same_hold_queue_their_own(self) -> None:
        jobs = iter(["105901", "105902"])

        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(
                cmd, 0, "", f"Submitted sentinel job {next(jobs) if 'start' in cmd else 0}\n"
            )

        rec = {"state": "TIMEOUT", "partition": "gpu", "timelimit": "2-00:00:00", "nodes": "c101-001"}
        with mock.patch.object(resume.subprocess, "run", run):
            kick = resume.replacement(_stage().t, rec, "Kick")
            other = resume.replacement(_stage(gpu=3).t, rec, "Other")
        self.assertEqual((kick, other), ("105901", "105902"), "never a hold another session queued")
        self.assertEqual(resume.owners("horizon"), {"105901": "Kick", "105902": "Other"})

    def test_the_job_id_is_cluster_devs_own_line_not_an_earlier_number(self) -> None:
        banner = "Welcome to Horizon. Allocation balance: 1234567 SU, 20261125.\n"

        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(cmd, 0, banner, "[cluster_dev] Submitted sentinel job 105901 (x).\n")

        with mock.patch.object(resume.subprocess, "run", run), mock.patch("sys.stderr"):
            self.assertEqual(resume.replacement(_stage().t, {"state": "TIMEOUT"}, "Kick"), "105901")

    def test_a_card_freed_on_another_hold_ends_the_wait_for_a_queued_one(self) -> None:
        asked = []

        def freed() -> str:
            asked.append(1)
            return "c103-020:107936:2" if len(asked) == 2 else ""

        with (
            mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: "PENDING|(None)|Priority"),
            mock.patch("sys.stderr"),
            self.assertRaises(resume.Freed) as ctx,
        ):
            resume.wait_running(_stage().t, "105901", "Kick", sleep=lambda s: None, freed=freed)
        self.assertEqual(str(ctx.exception), "c103-020:107936:2")
        self.assertEqual(len(asked), 2, "asked once every FREED_POLLS polls, not every poll")

    def test_a_long_queue_is_noted_once(self) -> None:
        answers = iter(["PENDING|(None)|Resources"] * 3 + ["RUNNING|c102-007|None"])
        clock = iter([0, 1, 7 * 3600, 8 * 3600, 9 * 3600, 10 * 3600])
        with (
            mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: next(answers) if "squeue" in cmd else ""),
            mock.patch.object(resume.time, "monotonic", lambda: next(clock)),
            mock.patch("sys.stderr"),
        ):
            node = resume.wait_running(_stage().t, "105901", "Kick", sleep=lambda s: None)
        self.assertEqual(node, "c102-007")
        self.assertEqual([e["kind"] for e in self.events()], ["hold_pending"])

    def test_a_failed_squeue_on_a_live_hold_keeps_waiting(self) -> None:
        for state in ("PENDING", "CONFIGURING", "REQUEUE_HOLD"):  # -P keeps long states whole
            # "" is what _login returns when squeue itself fails
            answers = {"squeue": iter(["", "RUNNING|c102-007|None"]), "sacct": iter([f"{state}\n"]), "calls": []}

            def login(t: ev.Target, cmd: str, timeout: float = 60, answers: dict = answers) -> str:
                answers["calls"].append(cmd)
                return next(answers["squeue" if "squeue" in cmd else "sacct"])

            with self.subTest(state), mock.patch.object(resume, "_login", login):
                self.assertEqual(resume.wait_running(_stage().t, "105901", "Kick", sleep=lambda s: None), "c102-007")
                self.assertIn("-P", next(c for c in answers["calls"] if "sacct" in c).split())

    def test_a_run_marked_resumed_ends_the_wait(self) -> None:
        polls = iter([False, False, True])
        with mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: "PENDING|(None)|Priority"):
            node = resume.wait_running(_stage().t, "105901", "Kick", sleep=lambda s: None, given_up=lambda: next(polls))
        self.assertEqual(node, "")

    def test_a_hold_sacct_says_ended_ends_the_wait(self) -> None:
        with (
            mock.patch.object(
                resume, "_login", lambda t, cmd, timeout=60: "" if "squeue" in cmd else "CANCELLED by 1\n"
            ),
            self.assertRaisesRegex(SystemExit, "105901 ended CANCELLED before it ran"),
        ):
            resume.wait_running(_stage().t, "105901", "Kick", sleep=lambda s: None)


class AfterCutTest(StateTest):
    def run_cut(
        self,
        resumes: str | None = None,
        confirm: str = "ok",
        wait: object = None,
        stop: str | None = None,
        own: str = "",
        started: bool = True,
        on_hold: str = "",
    ) -> tuple[ev.Stage | None, list[list[str]]]:
        files = {"status": None, "stop": stop, "pls_argv.json": json.dumps(ARGV), "resumes": resumes,
                 "log": "https://wandb.ai/e/p/runs/abc Learning iteration 1450/2000"}  # fmt: skip
        self.files = files
        launched, self.armed = [], []

        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            launched.append(cmd)
            on_own = own and own in cmd
            if on_own and not started:
                return subprocess.CompletedProcess(cmd, 1, "", "[res] card taken\n")
            return subprocess.CompletedProcess(cmd, 0, "", "[res] started detached on c102-007:gpu2 (stage /w/new)\n")

        self.queued = []

        def queue(t: ev.Target, rec: dict, holder: str) -> str:
            self.queued.append(t.job)
            return "105901"

        written = []
        patches = [
            mock.patch.object(
                resume, "hold_end", lambda t: {"state": "TIMEOUT", "partition": "gpu", "timelimit": "2:00:00"}
            ),
            mock.patch.object(
                resume.move, "read_stage", lambda st, rel: NEW_LOG if st.dir == "/w/new" else files.get(rel)
            ),
            mock.patch.object(resume.move, "wandb_checkpoints", lambda url: {1000: 1, 1400: 1}),
            # the run's W&B config recorded Newton
            mock.patch.object(resume.move, "keep_physics", lambda args, url: [*args, "physics=newton_mjwarp"]),
            mock.patch.object(resume, "replacement", queue),
            mock.patch.object(
                resume, "free_own_card", lambda t, holder, job="", prefer=-1, skip=frozenset(): on_hold if job else own
            ),
            mock.patch.object(resume, "wait_running", wait or (lambda t, job, holder, **k: "c102-007")),
            mock.patch.object(resume.move, "pin_code", lambda st, tag: ("kick", [])),
            mock.patch.object(resume.move, "confirm", lambda st, past, deadline: confirm),
            mock.patch.object(resume, "_card", lambda stage_dir, holder: (POOL, "c102-007", 2, "105901", "GPU-z")),
            mock.patch.object(resume.ev, "make_target", lambda *a: _stage(job="105901").t),
            mock.patch.object(
                resume, "_write", lambda st, files: written.extend(f for f in files.items() if f[0] == "resumes")
            ),
            mock.patch.object(resume.move, "arm_moved_recorder", lambda st, *a: self.armed.append(st.dir)),
            mock.patch.object(resume.res, "load_pools", lambda: [POOL]),
            mock.patch.object(resume.subprocess, "run", run),
            mock.patch("sys.stderr"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        new = resume.after_cut(_stage(), "Kick", "lease/abc")
        self.written = written
        return new, launched

    def test_a_cut_run_takes_the_free_card_its_replacement_hold_offers(self) -> None:
        _, [cmd] = self.run_cut(on_hold="c102-007:105901:0")
        head = cmd[: cmd.index("--")]
        self.assertEqual(head[head.index("--on") + 1], "c102-007:105901:0", "a sibling run leases index 2 there")

    def test_a_resume_whose_code_cannot_be_rebuilt_says_so_and_records_the_failure(self) -> None:
        def no_pin(st: object, tag: str) -> None:
            sys.exit("[move] cannot check out fbexplore_tasks at 04b6bd5d: No space left on device")

        with mock.patch.object(resume.move, "pin_code", no_pin), mock.patch("sys.stderr"):
            new = resume._pinned(
                _stage(), "Kick", "lease/abc", {}, 0, ([], "", []), ("", 0, 0), 0, "1", "n:1:0", 1, False
            )
        self.assertIsNone(new)
        [row] = self.events()
        self.assertEqual(row["kind"], "resume_failed")
        self.assertIn("No space left", row["why"])

    def test_a_cut_run_relaunches_on_the_same_card_of_the_new_hold_from_its_newest_checkpoint(self) -> None:
        new, [cmd] = self.run_cut()
        self.assertEqual(new.dir, "/w/new")
        args = cmd[cmd.index("--") + 1 :]
        head = cmd[: cmd.index("--")]
        self.assertEqual(head[head.index("--on") + 1], "c102-007:105901:2", "same card index on the new node")
        self.assertEqual(head[head.index("--wt") + 1], "kick", "the run's own code, pinned")
        self.assertIn("--detach", head)
        self.assertEqual(head.count("--holder"), 1, "the recorded holder is replaced, not repeated")
        self.assertEqual(args[args.index("--checkpoint") + 1], "model_1400.pt")
        self.assertEqual(args[args.index("--max_iterations") + 1], "600", "the budget the run had left")
        self.assertEqual(args[args.index("--seed") + 1], "3", "its own arguments kept")
        self.assertIn("physics=newton_mjwarp", args, "the backend it trained with, whatever the code's default")
        self.assertEqual(self.written, [("resumes", "1")])
        self.assertEqual(self.armed, ["/w/new"], "the resumed run's new W&B run gets its recorder")
        [ev_row] = self.events()
        self.assertEqual((ev_row["kind"], ev_row["new_job"], ev_row["ckpt"]), ("resumed", "105901", 1400))

    def test_a_resume_keeps_the_clusters_data_and_the_robot_files_it_was_launched_with(self) -> None:
        _, [cmd] = self.run_cut()
        head = cmd[: cmd.index("--")]
        self.assertIn("--keep-cluster-data", head, "a change in this workspace never blocks an unattended resume")
        self.assertIn("--cluster-assets", head, "no robot commit recorded: the cluster's copy again")
        refs = {"repos": {"hcrl_robots": {"commit": "abc", "dirty": 0}},
                "shared_data": {"motion_datasets": {"commit": "d", "cluster_differs": ["motion_datasets/a.pt"]}}}  # fmt: skip
        raw = json.dumps({"pls_refs": {"value": refs}})
        with mock.patch.object(resume.move, "read_stage", lambda st, rel: raw):
            once = resume.move.as_it_ran(["--holder", "S", "--cluster-assets"], _stage())
            again = resume.move.as_it_ran(once, _stage())
        self.assertEqual(once, ["--holder", "S", "--keep-cluster-data", "--known-differs", "motion_datasets/a.pt"])
        self.assertEqual(again, once, "a second resume does not pile the options up")

    def test_a_run_resumed_by_hand_elsewhere_is_not_resumed_again(self) -> None:
        self.continued = "/w/artifacts/res-eval/hand"  # its launch --load_run's the cut run's W&B run
        new, launched = self.run_cut()
        self.assertEqual((new, launched), (None, []), "no second relaunch of the same lineage")
        self.assertIn("another stage already continues", self.announced[-1][1])
        with resume._locked() as table:
            self.assertEqual(table["resumed"][_stage().dir], "/w/artifacts/res-eval/hand", "no later watch tries")
        self.assertEqual(self.events()[-1]["kind"], "resume_refused")

    def test_a_cut_and_its_resume_are_announced_once_to_the_runs_project(self) -> None:
        self.run_cut()
        kinds = [body.splitlines()[0] for _, body in self.announced]
        self.assertEqual(
            kinds, ["[run] lease/abc (Kick) was cut by its hold's end", "[run] lease/abc (Kick) was resumed"]
        )
        self.assertEqual({p for p, _ in self.announced}, {"Kick"})
        resumed = self.announced[1][1]
        for want in ("checkpoint: 1400", "new_hold: 105901", "wandb_before: https://wandb.ai/e/p/runs/abc",
                     "new_stage: /w/new", "wandb: https://wandb.ai/e/p/runs/xyz"):  # fmt: skip
            self.assertIn(want, resumed)
        resume.notify.milestone("resumed", _stage(), "Kick", "lease/abc")
        self.assertEqual(len(self.announced), 2, "a second watch on the same stage stays quiet")

    def test_a_run_that_cannot_resume_is_announced_as_not_resumed(self) -> None:
        self.run_cut(resumes="3")
        [(_, body)] = self.announced
        self.assertIn("was NOT resumed", body)
        self.assertIn("already resumed 3 times", body)

    def test_a_run_that_crashed_on_a_live_hold_is_announced_and_a_stopped_one_is_not(self) -> None:
        with mock.patch.object(resume, "hold_end", lambda t: {"state": "RUNNING"}), mock.patch.object(
            follow, "_probe", lambda st, cmd: "gone\n1"
        ), mock.patch.object(
            resume.move, "read_stage", lambda st, rel: {"status": "1"}.get(rel)
        ), mock.patch("sys.stderr"):  # fmt: skip
            self.assertIsNone(resume.after_cut(_stage(), "Kick", "lease/abc"))
        [(_, body)] = self.announced
        self.assertIn("ended before its target", body)
        self.assertIn("why: not cut (hold RUNNING)", body)
        st = _stage()
        st.dir = "/w/artifacts/res-eval/other"
        with mock.patch.object(resume, "hold_end", lambda t: {"state": "TIMEOUT"}), mock.patch.object(
            resume.move, "read_stage", lambda st, rel: {"stop": ""}.get(rel)
        ), mock.patch("sys.stderr"):  # fmt: skip
            resume.after_cut(st, "Kick", "lease/abc")
        self.assertEqual(len(self.announced), 1, "a pls run --stop is no news")

    def test_a_decided_stage_leaves_the_pending_table(self) -> None:
        with resume._locked() as table:  # a released lease's run: no watch has claimed it
            table["pending"][_stage().dir] = {"holder": "Kick", "pool": "horizon", "host": "c102-007", "gpu": 2,
                                              "job": "100", "uuid": ""}  # fmt: skip
        new, launched = self.run_cut(resumes="3")
        self.assertEqual((new, launched), (None, []))
        with resume._locked() as table:
            self.assertEqual(table["pending"], {}, "a later watch does not decide it again")

    def test_a_released_leases_run_is_resumed_by_one_watch_and_the_next_stands_down(self) -> None:
        with resume._locked() as table:  # keep_cut_runs' row: no pid, so the first watch to decide it claims it
            table["pending"][_stage().dir] = {"holder": "Kick", "pool": "horizon", "host": "c102-007", "gpu": 2,
                                              "job": "100", "uuid": ""}  # fmt: skip
        first, launched = self.run_cut()
        self.assertEqual((first.dir, len(launched)), ("/w/new", 1))
        self.assertIsNone(resume.after_cut(_stage(), "Kick", "lease/abc"), "a second watch on the same run")
        self.assertEqual(len(launched), 1, "relaunched once")
        with resume._locked() as table:
            self.assertEqual((table["pending"], table["resumed"]), ({}, {_stage().dir: "/w/new"}))

    def test_a_chain_resumed_three_times_is_left_cut(self) -> None:
        new, launched = self.run_cut(resumes="3")
        self.assertIsNone(new)
        self.assertEqual(launched, [])
        self.assertEqual(self.events()[0]["kind"], "resume_refused")

    def test_a_replacement_that_ends_unused_is_forgotten_and_reported(self) -> None:
        with resume._locked() as table:
            table["holds"]["100:Kick"] = "105901"

        def ended(t: ev.Target, job: str, holder: str, **k: object) -> str:
            raise SystemExit("[resume] replacement hold 105901 ended before it ran")

        new, launched = self.run_cut(wait=ended)
        self.assertEqual((new, launched), (None, []))
        self.assertEqual(self.events()[0]["kind"], "resume_failed")
        with resume._locked() as table:
            self.assertEqual((table["holds"], table["resumed"]), ({}, {}), "a re-armed watch queues a fresh hold")
            row = table["pending"]["/w/artifacts/res-eval/abc"]
        self.assertEqual((row["pid"], row["failed"]), (0, "105901"), "kept, unclaimed, for the re-armed watch")
        [(_, st)] = resume.pending_stages("Kick", [POOL])
        self.assertEqual(st.dir, "/w/artifacts/res-eval/abc")
        self.assertEqual(resume.claim(st, "Kick"), "", "the re-armed watch claims it")

    def test_a_relaunch_that_fails_on_its_replacement_hold_is_left_for_the_next_watch(self) -> None:
        with mock.patch.object(resume, "_relaunch", lambda *a, **k: None):
            new, _ = self.run_cut()
        self.assertIsNone(new)
        with resume._locked() as table:
            row = table["pending"]["/w/artifacts/res-eval/abc"]
        self.assertEqual((row["pid"], row["failed"]), (0, "105901"))
        self.assertEqual([st.dir for _, st in resume.pending_stages("Kick", [POOL])], ["/w/artifacts/res-eval/abc"])

    def test_a_failed_resume_a_later_watch_finds_stopped_is_dropped(self) -> None:
        with resume._locked() as table:
            table["pending"]["/w/artifacts/res-eval/abc"] = {"holder": "Kick", "pool": "horizon", "host": "c101-001",
                                                             "gpu": 2, "job": "100", "uuid": "", "pid": 0,
                                                             "failed": "105901", "failed_by": 1}  # fmt: skip
        new, launched = self.run_cut(stop="")
        self.assertEqual((new, launched), (None, []))
        self.assertEqual(resume.pending_stages("Kick", [POOL]), [], "decided: not left for every later watch")

    def test_a_run_waiting_on_a_queued_hold_resumes_on_a_card_that_frees_elsewhere(self) -> None:
        def wait(t: ev.Target, job: str, holder: str, **k: object) -> str:
            raise resume.Freed("c103-020:107936:2")

        new, [cmd] = self.run_cut(wait=wait)
        self.assertEqual(new.dir, "/w/new")
        head = cmd[: cmd.index("--")]
        self.assertEqual(head[head.index("--on") + 1], "c103-020:107936:2")

    def test_a_failed_relaunch_on_a_freed_card_goes_back_to_waiting_and_skips_that_card(self) -> None:
        calls = []

        def wait(t: ev.Target, job: str, holder: str, freed: object = None, **k: object) -> str:
            calls.append(freed)
            if len(calls) == 1:
                raise resume.Freed("c103-020:107936:2")
            return "c102-007"

        new, launched = self.run_cut(wait=wait, own="c103-020:107936:2", started=False)
        self.assertEqual(len(calls), 2, "it waited again after the freed card's relaunch failed")
        self.assertEqual(calls[1](), "", "the card it failed on is not offered a second time")
        self.assertEqual(launched[-1][launched[-1].index("--on") + 1], "c102-007:105901:2", "then the hold ran")
        self.assertIsNotNone(new)

    def test_a_run_stopped_while_its_hold_queued_is_not_relaunched(self) -> None:
        def stopped_meanwhile(t: ev.Target, job: str, holder: str, **k: object) -> str:
            self.files["stop"] = ""  # `pls run --stop` touches an empty stop file
            return "c102-007"

        new, launched = self.run_cut(wait=stopped_meanwhile)
        self.assertEqual((new, launched), (None, []))
        [row] = self.events()
        self.assertEqual((row["kind"], row["new_job"]), ("resume_refused", "105901"))

    def test_a_run_resumed_by_hand_while_its_hold_queued_is_not_relaunched(self) -> None:
        def resumed_meanwhile(t: ev.Target, job: str, holder: str, given_up: object = None, **k: object) -> str:
            with mock.patch.object(resume.ls, "locked_state", lambda: MarkResumedTest.leases()):
                resume.mark_resumed(["abc"], "Kick", "/w/hand")
            self.assertTrue(given_up(), "the wait ends")
            return ""

        new, launched = self.run_cut(wait=resumed_meanwhile)
        self.assertEqual((new, launched), (None, []))
        self.assertEqual([e["kind"] for e in self.events()], ["resumed_by_hand", "resume_refused"])
        self.assertEqual(resume.pending_stages("Kick", [POOL]), [])

    def test_a_resume_is_pending_while_it_runs_and_cleared_after(self) -> None:
        seen = []

        def wait(t: ev.Target, job: str, holder: str, **k: object) -> str:
            with resume._locked() as table:
                rows = dict(table["pending"])
            seen.append((rows, resume.pending_stages("Kick", [POOL])))
            return "c102-007"

        self.run_cut(wait=wait)
        [(rows, [(label, st)])] = seen
        row = rows["/w/artifacts/res-eval/abc"]
        self.assertEqual((label, st.dir), ("resume:100", "/w/artifacts/res-eval/abc"))
        self.assertEqual((row["holder"], row["job"], row["gpu"], row["host"]), ("Kick", "100", 2, "c101-001"))
        self.assertEqual(resume.pending_stages("Kick", [POOL]), [], "cleared once the resume ended")
        self.assertEqual(resume.pending_stages("Latent", [POOL]), [])

    def test_a_relaunch_that_never_trains_is_reported_not_watched(self) -> None:
        new, _ = self.run_cut(confirm="timeout")
        self.assertIsNone(new)
        self.assertEqual(self.armed, [])
        self.assertEqual(self.events()[0]["kind"], "resume_unconfirmed")


class AdoptTest(StateTest):
    RUN_SH = ev.slurm_runner_script(_stage().t, "/w/artifacts/res-eval/abc", "train.py", [], "/w", python="py")

    def adopt(self, argv: list[str] = ARGV, job: str = "", leased: list[str] = ()) -> list:
        files = {"pls_argv.json": json.dumps(argv), "run.sh": self.RUN_SH}
        store = [mock.Mock(stages=list(leased), stage="")]
        with (
            mock.patch.object(
                resume.ev,
                "make_target",
                lambda pool, host, gpu, job="", uuid="": ev.Target(
                    "horizon", "slurm", host, gpu, "u@login", "/w", "/w/artifacts", job=job, uuid=uuid
                ),
            ),
            mock.patch.object(resume.move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(resume.ls, "locked_store", lambda: mock.MagicMock(__enter__=lambda s: store)),
            mock.patch("sys.stderr"),
        ):
            return resume.adopt("horizon", ["abc"], "Kick", [POOL], job)

    def test_a_cut_run_dropped_from_the_table_goes_back_with_its_card_and_cut_hold(self) -> None:
        [(label, st)] = self.adopt()
        self.assertEqual((label, st.dir, st.t.host, st.t.gpu, st.t.uuid, st.t.job),
                         ("resume:100", "/w/artifacts/res-eval/abc", "c101-001", 2, "GPU-a", "100"))  # fmt: skip
        with resume._locked() as table:
            row = table["pending"][st.dir]
        self.assertEqual((row["holder"], row["job"], row["pid"]), ("Kick", "100", 0), "unclaimed, for this watch")
        self.assertEqual(resume.claim(st, "Kick"), "")

    def test_a_run_another_stage_already_continues_is_refused(self) -> None:
        self.continued = "/w/artifacts/res-eval/hand"
        got = ("https://wandb.ai/e/p/runs/abc", 3414, 4000)
        with mock.patch.object(resume.move, "progress", lambda log: got), self.assertRaises(SystemExit) as e:
            self.adopt()
        self.assertIn("already continued", str(e.exception))
        with resume._locked() as table:
            self.assertEqual(table["pending"], {})
            self.assertEqual(table["resumed"]["/w/artifacts/res-eval/abc"], "/w/artifacts/res-eval/hand")

    def test_another_holders_or_a_leased_or_an_unplaceable_run_is_refused(self) -> None:
        for kw, why in (({"argv": ["--holder", "Other", "x"]}, "no recorded launch by Kick"),
                        ({"leased": ["/w/artifacts/res-eval/abc"]}, "a lease still records")):  # fmt: skip
            with self.assertRaises(SystemExit) as e:
                self.adopt(**kw)
            self.assertIn(why, str(e.exception))
        with mock.patch.object(self, "RUN_SH", self.RUN_SH.replace("another step of job 100", "")):
            with self.assertRaises(SystemExit) as e:
                self.adopt()
            self.assertIn("pass --job", str(e.exception))
            self.assertEqual(self.adopt(job="100")[0][0], "resume:100")
        with resume._locked() as table:
            table["pending"]["/w/artifacts/res-eval/abc"]["pid"] = os.getppid()  # a live watch resumes it
        with self.assertRaises(SystemExit) as e:
            self.adopt()
        self.assertIn("being resumed by a watch", str(e.exception))
        with resume._locked() as table:
            table["pending"].clear()
        with resume._locked() as table:
            table["resumed"]["/w/artifacts/res-eval/abc"] = "/w/new"
        with self.assertRaises(SystemExit):
            self.adopt(job="100")


class RestartedTest(StateTest):
    """A relaunch that trains from scratch under the resumed name is stopped and reported, never passed as resumed."""

    def test_a_relaunch_that_did_not_load_its_checkpoint_is_stopped(self) -> None:
        stopped = []

        def stop(on: str, stage_id: str, holder: str, pools: list) -> int:
            stopped.append((on, stage_id, holder))
            return 0

        with mock.patch.object(resume.ev, "cmd_stop_stage", stop), mock.patch("sys.stderr"):
            new, launched = AfterCutTest.run_cut(
                self, confirm="restarted from iteration 0: model_1400.pt was not loaded"
            )
        self.assertIsNone(new)
        self.assertEqual(stopped, [("horizon", "/w/new", "Kick")])
        self.assertEqual(self.armed, [], "no recorder armed for it")
        [cmd] = launched
        self.assertEqual(cmd[cmd.index("--load_run") + 1], "https://wandb.ai/e/p/runs/abc")


class OwnCardTest(StateTest):
    """A cut run resumes on a free card of a running hold its holder already has, before queuing a new one."""

    def test_a_free_card_on_an_own_running_hold_takes_the_resume(self) -> None:
        new, launched = AfterCutTest.run_cut(self, own="c103-020:107936:1")
        self.assertIsNotNone(new)
        self.assertEqual(self.queued, [], "no replacement hold queued")
        [cmd] = launched
        self.assertEqual(cmd[cmd.index("--on") + 1], "c103-020:107936:1")

    def test_a_failed_relaunch_there_falls_back_to_a_replacement_hold(self) -> None:
        new, launched = AfterCutTest.run_cut(self, own="c103-020:107936:1", started=False)
        self.assertEqual(self.queued, ["100"])
        self.assertEqual([c[c.index("--on") + 1] for c in launched], ["c103-020:107936:1", "c102-007:105901:2"])
        self.assertIsNotNone(new)

    def leases(self) -> None:
        """A lease store with Kick's hold 107936, Other's 109498, the shared 109499 and the cut hold 100."""
        p = mock.patch.object(resume.ls, "STORE", Path(tempfile.mkdtemp(dir=self.d)) / "leases.json")
        p.start()
        self.addCleanup(p.stop)
        with resume.ls.locked_state() as (store, _):
            for lid, key, card, holder, job in [  # keyed by the card's uuid, as res.claim records them
                ("a1", "GPU-c103-020-0", "c103-020:0 (job 107936)", "Kick", "107936"),  # Kick's running hold
                ("b1", "GPU-c128-012-0", "c128-012:0 (job 109498)", "Other", "109498"),  # Other's hold
                ("a3", "GPU-c128-013-0", "c128-013:0 (job 109499)", "Kick", "109499"),  # a hold both lease on
                ("b2", "GPU-c128-013-1", "c128-013:1 (job 109499)", "Other", "109499"),
                ("a2", "GPU-c101-001-2", "c101-001:2 (job 100)", "Kick", "100"),  # the cut hold itself
            ]:
                store.append(resume.ls.Lease(lid, key, card, "horizon (horizon)", holder, job=job))
        p = mock.patch.object(resume.res, "load_pools", lambda: [POOL])
        p.start()
        self.addCleanup(p.stop)

    def lookup(
        self, cards: list[Card], reserve: list[tuple[str, str]] = (), sacct: str = "", fresh: bool = True
    ) -> dict[str, str]:
        """free_own_card per holder over :meth:`leases`' store (a new one if ``fresh``); ``sacct`` is the login's."""
        if fresh:
            self.leases()
        with resume.ls.locked_state() as (_, reservations):
            reservations.clear()
            for rid, (holder, key) in enumerate(reserve):
                reservations.append(resume.ls.Reservation(f"r{rid}", holder, keys=key, expires=time.time() + 3600))
        with (
            mock.patch.object(resume.res, "probe_all", lambda pools: [Report("horizon (horizon)", "slurm", cards)]),
            mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: sacct),
        ):
            return {h: resume.free_own_card(_stage().t, h) for h in ("Kick", "Other", "Nobody")}

    @staticmethod
    def card(host: str, gpu: int, job: str, state: str = "free") -> Card:
        return Card("horizon", host, gpu, "GH200", 0, 97000, 0, state=state, job=job, uuid=f"GPU-{host}-{gpu}")

    def test_runs_cut_together_each_pick_their_own_free_card(self) -> None:
        """Three resumes probe before any has claimed: each still gets a different card, and a fourth gets none."""
        card = self.card
        self.leases()
        cards = [card("c103-020", i, "107936") for i in (2, 3, 4)]
        with (
            mock.patch.object(resume.res, "probe_all", lambda pools: [Report("horizon (horizon)", "slurm", cards)]),
            mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: ""),
        ):
            t = _stage().t
            got = [resume.pick_card(t, "Kick", f"/w/s{i}") for i in range(4)]
            again = resume.pick_card(t, "Kick", "/w/s0")
        self.assertEqual(got, ["c103-020:107936:2", "c103-020:107936:3", "c103-020:107936:4", ""])
        self.assertEqual(again, "c103-020:107936:2", "a stage keeps its own pick")

    def test_on_its_replacement_hold_a_run_keeps_its_index_when_free_else_takes_an_unleased_card(self) -> None:
        """Runs cut together share one replacement: a sibling already leases the cut run's index there."""
        card = self.card
        self.leases()
        cards = [card("c124-004", 0, "114654"), card("c124-004", 2, "114654"), card("c124-004", 3, "114654")]
        with (
            mock.patch.object(resume.res, "probe_all", lambda pools: [Report("horizon (horizon)", "slurm", cards)]),
            mock.patch.object(resume, "_login", lambda t, cmd, timeout=60: ""),
        ):
            self.assertEqual(resume.free_own_card(_stage().t, "Kick", job="114654", prefer=2), "c124-004:114654:2")
            with resume.ls.locked_store() as store:
                store.append(resume.ls.Lease("cf5543", "GPU-c124-004-2", "c124-004:2", "horizon (horizon)", "Kick",
                                             job="114654"))  # fmt: skip
            self.assertEqual(resume.free_own_card(_stage().t, "Kick", job="114654", prefer=2), "c124-004:114654:0")

    def test_only_a_free_unleased_card_of_the_holders_own_other_hold_is_picked(self) -> None:
        card = self.card
        cards = [
            card("c103-020", 0, "107936"),  # leased by Kick's own run
            card("c128-012", 1, "109498"),  # free, on Other's hold
            card("c101-001", 3, "100"),  # free, but on the cut hold
            card("c103-020", 1, "107936", state="busy"),
            card("c103-020", 2, "107936"),  # the one
        ]
        found = self.lookup(cards)
        self.assertEqual(found, {"Kick": "c103-020:107936:2", "Other": "c128-012:109498:1", "Nobody": ""})

    def test_a_free_card_on_a_hold_two_sessions_lease_on_is_never_taken(self) -> None:
        found = self.lookup([self.card("c128-013", 2, "109499"), self.card("c128-013", 3, "109499")])
        self.assertEqual(found, {"Kick": "", "Other": "", "Nobody": ""})

    def test_a_hold_recorded_as_the_holders_lends_its_free_cards_to_them_alone(self) -> None:
        self.leases()
        resume.own("horizon", "109499", "Kick", force=True)  # Other leases a card on it, by agreement
        found = self.lookup([self.card("c128-013", 2, "109499")], sacct="109499|RUNNING\n", fresh=False)
        self.assertEqual(found, {"Kick": "c128-013:109499:2", "Other": "", "Nobody": ""})

    def test_a_hold_recorded_as_anothers_is_not_the_holders_though_only_they_lease_on_it(self) -> None:
        self.leases()
        resume.own("horizon", "107936", "Other", force=True)
        found = self.lookup([self.card("c103-020", 2, "107936")], sacct="107936|RUNNING\n", fresh=False)
        self.assertEqual(found, {"Kick": "", "Other": "c103-020:107936:2", "Nobody": ""})

    def test_recording_a_hold_another_session_leases_on_needs_force_and_names_it(self) -> None:
        self.leases()
        with self.assertRaises(SystemExit) as ctx:
            resume.own("horizon", "109499", "Kick")
        self.assertIn("Other also lease on hold 109499", str(ctx.exception))
        self.assertEqual(resume.own("horizon", "107936", "Kick"), "", "only Kick leases there")

    def test_recording_another_holders_hold_needs_force(self) -> None:
        self.leases()
        self.assertEqual(resume.own("horizon", "109499", "Kick", force=True), "")
        with self.assertRaises(SystemExit):
            resume.own("horizon", "109499", "Other")
        self.assertEqual(resume.own("horizon", "109499", "Other", force=True), "Kick")
        self.assertEqual(resume.owners("horizon"), {"109499": "Other"})
        self.assertEqual(resume.owners("delta"), {}, "a record is the cluster's own")

    def test_a_record_whose_hold_ended_is_dropped_and_one_sacct_cannot_place_is_kept(self) -> None:
        self.leases()
        resume.own("horizon", "107936", "Kick")
        resume.own("horizon", "200", "Kick")
        self.lookup([], sacct="107936|COMPLETED\n", fresh=False)
        self.assertEqual(resume.owners("horizon"), {"200": "Kick"})
        self.lookup([], sacct="", fresh=False)  # sacct failed: nothing is dropped
        self.assertEqual(resume.owners("horizon"), {"200": "Kick"})

    def test_a_card_reserved_for_another_holder_is_skipped_and_ones_own_reservation_is_not(self) -> None:
        cards = [self.card("c103-020", 2, "107936")]
        self.assertEqual(self.lookup(cards, [("Other", "GPU-c103-020-2")])["Kick"], "")
        self.assertEqual(self.lookup(cards, [("Kick", "GPU-c103-020-2")])["Kick"], "c103-020:107936:2")


class MarkResumedTest(StateTest):
    def setUp(self) -> None:
        super().setUp()
        p = mock.patch.object(resume.ls, "locked_state", lambda: self.leases())
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def leases(*held: object) -> mock.MagicMock:
        return mock.MagicMock(__enter__=lambda s: (list(held), []))

    def cut(self, name: str, job: str = "100", holder: str = "Kick") -> None:
        with resume._locked() as table:
            table["pending"][f"/w/artifacts/res-eval/{name}"] = {"holder": holder, "pool": "horizon",
                                                                 "host": "c101-001", "gpu": 2, "job": job, "uuid": "",
                                                                 "pid": 0, "failed": "105901"}  # fmt: skip
            table["holds"][f"{job}:{holder}"] = "105901"

    def test_a_run_resumed_by_hand_leaves_the_table_and_its_unneeded_hold_is_named(self) -> None:
        self.cut("abc")
        self.assertEqual([d for d, _ in resume.cut_runs("Kick")], ["/w/artifacts/res-eval/abc"])
        self.assertEqual(resume.mark_resumed(["abc"], "Kick", "/w/hand"), [("horizon", "105901")])
        self.assertEqual(resume.pending_stages("Kick", [POOL]), [], "no later watch adopts it")
        self.assertEqual(resume.claim(_stage(), "Kick"), "already resumed as /w/hand")
        with resume._locked() as table:
            self.assertEqual(table["holds"], {"100:Kick": "105901"}, "a sibling still to be claimed joins it")
        [row] = self.events()
        self.assertEqual((row["kind"], row["stage"], row["new_stage"]),
                         ("resumed_by_hand", "/w/artifacts/res-eval/abc", "/w/hand"))  # fmt: skip

    def test_a_hold_another_cut_run_still_waits_on_is_kept(self) -> None:
        self.cut("abc")
        self.cut("def")
        self.assertEqual(resume.mark_resumed(["/w/artifacts/res-eval/abc"], "Kick"), [])
        self.assertEqual(resume.claim(_stage(), "Kick"), f"already resumed as {resume.BY_HAND}")
        self.assertEqual([d for d, _ in resume.cut_runs("Kick")], ["/w/artifacts/res-eval/def"])
        with resume._locked() as table:
            self.assertEqual(table["holds"], {"100:Kick": "105901"})

    def test_a_hold_a_resumed_sibling_runs_on_is_not_named_for_dropping(self) -> None:
        self.cut("abc")
        with mock.patch.object(resume.ls, "locked_state", lambda: self.leases(mock.Mock(job="105901"))):
            self.assertEqual(resume.mark_resumed(["abc"], "Kick"), [])

    def test_a_run_marked_resumed_before_its_relaunch_is_not_relaunched(self) -> None:
        resume._mark_resumed(_stage().dir, resume.BY_HAND)
        with mock.patch.object(resume.move, "pin_code", side_effect=AssertionError("pinned")), mock.patch("sys.stderr"):
            self.assertIsNone(
                resume._pinned(_stage(), "Kick", "l", {}, 0, ([], "", []), ("", 0, 0), 0, "1", "", 1, True)
            )

    def test_an_unknown_ambiguous_or_others_run_is_refused(self) -> None:
        self.cut("abc", holder="Other")
        self.cut("abc2/abc", job="101")
        for stages, why in ((["zzz"], "no cut run"), (["abc"], "pass its full dir"),
                            (["/w/artifacts/res-eval/abc"], "is Other's")):  # fmt: skip
            with self.subTest(why), self.assertRaisesRegex(SystemExit, why):
                resume.mark_resumed(stages, "Kick")
        with resume._locked() as table:
            self.assertEqual((len(table["pending"]), table["resumed"]), (2, {}), "nothing recorded on a refusal")


class ClaimTest(StateTest):
    def test_a_second_watch_stands_down_while_the_first_resumes_the_run(self) -> None:
        with resume._locked() as table:
            table["pending"]["/w/artifacts/res-eval/abc"] = {"holder": "Kick", "pid": 1}  # pid 1 is always alive
        self.assertIn("another watch (pid 1)", resume.claim(_stage(), "Kick"))

    def test_a_dead_watchs_claim_passes_on_and_a_resumed_run_is_never_relaunched(self) -> None:
        with resume._locked() as table:
            table["pending"]["/w/artifacts/res-eval/abc"] = {"holder": "Kick", "pid": 2**22 + 7}  # no such process
        self.assertEqual(resume.claim(_stage(), "Kick"), "", "the claim of a watch that died is taken over")
        resume._mark_resumed("/w/artifacts/res-eval/abc", "/w/new")
        self.assertEqual(resume.claim(_stage(), "Kick"), "already resumed as /w/new")

    def test_after_cut_does_not_relaunch_a_run_another_watch_is_resuming(self) -> None:
        with resume._locked() as table:
            table["pending"]["/w/artifacts/res-eval/abc"] = {"holder": "Kick", "pid": 1}
        files = {"status": None, "stop": None, "pls_argv.json": json.dumps(ARGV), "resumes": None,
                 "log": "https://wandb.ai/e/p/runs/abc Learning iteration 1450/2000"}  # fmt: skip
        with (
            mock.patch.object(resume, "hold_end", lambda t: {"state": "TIMEOUT", "partition": "gpu", "timelimit": "1"}),
            mock.patch.object(resume.move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(resume.move, "wandb_checkpoints", lambda url: {1400: 1}),
            mock.patch.object(resume, "replacement", side_effect=AssertionError("queued a second hold")),
            mock.patch("sys.stderr"),
        ):
            self.assertIsNone(resume.after_cut(_stage(), "Kick", "lease/abc"))
        with resume._locked() as table:
            self.assertEqual(table["pending"]["/w/artifacts/res-eval/abc"]["pid"], 1, "its claim stays the other's")


class ContinuedByTest(unittest.TestCase):
    def test_a_stage_whose_launch_loads_the_cut_runs_w_and_b_run_continues_it(self) -> None:
        hand = json.dumps(["--holder", "S", "train.py", "--", "--load_run", "https://wandb.ai/e/p/runs/abc"])
        own = json.dumps(["--holder", "S", "train.py", "--", "--load_run", "https://wandb.ai/e/p/runs/old"])
        other = json.dumps(["--holder", "S", "train.py", "--", "--run_name", "runs/abcd"])
        out = (f"== /w/artifacts/res-eval/abc/pls_argv.json\n{own}\n== /w/artifacts/res-eval/zz/pls_argv.json\n"
               f"{other}\n== /w/artifacts/res-eval/hand/pls_argv.json\n{hand}\n")  # fmt: skip
        with mock.patch.object(resume, "_login", lambda t, cmd: out):
            got = resume.continued_by(_stage().t, "/w/artifacts/res-eval/abc", "https://x.ai/e/p/runs/abc")
        self.assertEqual(got, "/w/artifacts/res-eval/hand")
        with mock.patch.object(resume, "_login", lambda t, cmd: out.split("== /w/artifacts/res-eval/hand")[0]):
            self.assertEqual(resume.continued_by(_stage().t, "/w/artifacts/res-eval/abc", "https://x/e/p/runs/abc"), "")


class NotifyTest(unittest.TestCase):
    def test_facts_read_the_runs_w_and_b_run_last_iteration_and_failure_lines(self) -> None:
        out = "https://wandb.ai/e/p/runs/abc\n__IT__\nLearning iteration 3414/4000\n__ERR__\nTraceback\nValueError: x\n"
        with mock.patch.object(follow, "_probe", lambda st, cmd: out):
            got = notify.facts(_stage())
        self.assertEqual(got, {"wandb": "https://wandb.ai/e/p/runs/abc", "iteration": "3414/4000",
                               "log": "Traceback | ValueError: x"})  # fmt: skip
        self.assertEqual(
            notify.text("ended", "l", "Kick", {"why": "x", "job": None}),
            "[run] l (Kick) ended before its target\nwhy: x",
        )

    def test_the_owner_is_the_stages_project_then_pls_project_then_the_holders_project_part(self) -> None:
        with mock.patch.object(resume.move, "read_stage", lambda st, rel: "SSTI\n"):
            self.assertEqual(notify.owner(_stage(), "Kick/t1"), "SSTI")
        with mock.patch.object(resume.move, "read_stage", lambda st, rel: None):
            with mock.patch.dict(os.environ, {"PLS_PROJECT": "chan_01abc"}):
                self.assertEqual(notify.owner(_stage(), "Kick/t1"), "chan_01abc")
            with mock.patch.dict(os.environ, {"PLS_PROJECT": ""}):
                self.assertEqual(notify.owner(_stage(), "Skill blending/arm A"), "Skill blending")


class WatchTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.announced: list[tuple[str, str]] = []
        self.ended = ""  # what the stage's stop and status probe prints
        for obj, name, new in (
            (notify, "SENT", Path(tmp.name) / "announced.json"),
            (notify, "send", lambda project, body: self.announced.append((project, body)) or True),
            (notify, "owner", lambda st, holder: holder),
            (notify, "facts", lambda st: {"wandb": "https://wandb.ai/e/p/runs/xyz", "iteration": "1999/2000"}),
            (follow, "_probe", lambda st, cmd: self.ended),
        ):
            p = mock.patch.object(obj, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_a_finished_run_is_announced_once_and_a_stopped_one_never(self) -> None:
        with mock.patch.object(follow, "_watch_once", lambda *a: 0), mock.patch("sys.stderr"):
            follow.watch(_stage(), "e/p/xyz", 2000, "lbl", holder="Kick")
            follow.watch(_stage(), "e/p/xyz", 2000, "lbl", holder="Kick")
        [(project, body)] = self.announced
        self.assertEqual(project, "Kick")
        self.assertIn("[run] lbl (Kick) finished", body)
        self.assertIn("wandb: https://wandb.ai/e/p/runs/xyz", body)
        self.ended = "stop"
        st = ev.Stage(ev.Target("box", "ssh", "h", 0, "u@h", "/w", "/w"))
        st.dir = "/w/res-eval/s"
        with mock.patch.object(follow, "_watch_once", lambda *a: 1), mock.patch("sys.stderr"):
            follow.watch(st, "e/p/xyz", 2000, "lbl", holder="Kick")
        self.assertEqual(len(self.announced), 1)
        self.ended = ""  # its runner lives: a stall or a lost log, never an end
        with mock.patch.object(follow, "_watch_once", lambda *a: 1), mock.patch("sys.stderr"):
            follow.watch(st, "e/p/xyz", 2000, "lbl", holder="Kick")
        self.assertIn("is no longer watched", self.announced[-1][1])
        self.ended = "gone\n1"
        with mock.patch.object(follow, "_watch_once", lambda *a: 1), mock.patch("sys.stderr"):
            follow.watch(st, "e/p/xyz", 2000, "lbl", holder="Kick")
        self.assertIn("why: the run exited 1", self.announced[-1][1], "its real end still reaches the project")

    def test_a_cut_slurm_run_is_watched_on_after_its_resume(self) -> None:
        old, new = _stage(), _stage(job="105901")
        new.dir = "/w/new"
        codes = iter([1, 0])
        watched = []

        def once(stage: ev.Stage, run: str, target: int, label: str, launch: object) -> int:
            watched.append(stage.dir)
            return next(codes)

        with (
            mock.patch.object(follow, "_watch_once", once),
            mock.patch.object(resume, "after_cut", lambda st, holder, label: new),
            mock.patch.object(follow, "started", lambda st: ("e/p/xyz", 2000)),
        ):
            rc = follow.watch(old, "e/p/abc", 2000, "lbl", holder="Kick")
        self.assertEqual((rc, watched), (0, [old.dir, "/w/new"]))

    def test_a_rewatched_run_already_cut_is_resumed(self) -> None:
        new = _stage(job="105901")
        new.dir = "/w/new"
        got = iter([None, ("e/p/xyz", 2000)])
        with (
            mock.patch.object(follow, "_watch_once", lambda *a: 0),
            mock.patch.object(resume, "after_cut", lambda st, holder, label: new),
            mock.patch.object(follow, "started", lambda st: next(got)),
            mock.patch.object(follow, "REWATCH_STAGGER_S", 0),
            mock.patch("sys.stderr"),
        ):
            self.assertEqual(follow.rewatch([("resume:100", _stage())], holder="Kick"), 0)

    def test_without_a_holder_or_off_slurm_a_dead_run_is_just_reported(self) -> None:
        with mock.patch.object(follow, "_watch_once", lambda *a: 1), mock.patch.object(resume, "after_cut") as cut:
            self.assertEqual(follow.watch(_stage(), "r", 10, "l"), 1)
            cut.assert_not_called()


class EventsTest(StateTest):
    def test_events_print_one_json_line_each(self) -> None:
        resume.event(kind="resumed", label="x")
        resume.event(kind="hold_queued", new_job="1")
        with mock.patch("builtins.print") as out:
            resume.print_events()
        self.assertEqual([json.loads(c.args[0])["kind"] for c in out.call_args_list], ["resumed", "hold_queued"])


class ReleasedLeaseTest(StateTest):
    """A lease `pls res status` releases at its hold's end hands its runs to the table `pls run --watch` reads."""

    def test_a_released_slurm_leases_runs_stay_pending_for_the_watch(self) -> None:
        p = mock.patch.object(resume.ls, "STORE", self.d / "leases.json")
        p.start()
        self.addCleanup(p.stop)
        # a lease as res.claim records one on a SLURM card
        cut = ev.ls.Lease("9136af", "GPU-0b4c", "c103-021:3 (job 107937)", "horizon (horizon)", "Latent", job="107937")
        cut.stages, cut.stage = ["/w/res-eval/old", "/w/res-eval/0e4c"], "/w/res-eval/0e4c"
        box = ev.ls.Lease("b2", "pepi:1", "pepi:1", "larg", "Latent")
        box.stage = "/w/box"
        ev.ls.keep_cut_runs([(cut, "job 107937 ended"), (box, "idle for 30 min")])
        target = lambda pool, host, gpu, job, uuid: ev.Target(pool.name, "slurm", host, gpu, job=job, uuid=uuid)  # noqa: E731
        with mock.patch.object(resume.ev, "make_target", target):
            found = resume.pending_stages("Latent", [POOL])
        self.assertEqual(
            sorted(st.dir for _, st in found), ["/w/res-eval/0e4c", "/w/res-eval/old"], "a box run is not one"
        )
        t = found[0][1].t
        self.assertEqual((t.pool, t.host, t.gpu, t.job, t.uuid), ("horizon", "c103-021", 3, "107937", "GPU-0b4c"))

    def test_a_run_cut_on_a_partition_without_a_profile_resumes_through_its_clusters(self) -> None:
        p = mock.patch.object(resume.ls, "STORE", self.d / "leases.json")
        p.start()
        self.addCleanup(p.stop)
        cut = ev.ls.Lease("9136af", "GPU-0b4c", "c127-012:0 (job 127648)", "horizon (gpu-dev)", "s", job="127648")
        cut.stage = "/w/res-eval/0e4c"
        ev.ls.keep_cut_runs([(cut, "job 127648 ended")])
        target = lambda pool, host, gpu, job, uuid: ev.Target(pool.name, "slurm", host, gpu, job=job, uuid=uuid)  # noqa: E731
        pools = [
            Pool("delta", "slurm", {"login": "u@login.delta.x"}),
            Pool("horizon", "slurm", {"login": "u@horizon.x"}),
        ]
        with mock.patch.object(resume.ev, "make_target", target):
            self.assertEqual([st.t.pool for _, st in resume.pending_stages("s", pools)], ["horizon"])


class SlurmProfileTest(unittest.TestCase):
    """A lease on a hold that already ended still maps to its cluster profile, so `pls run --watch` can resume it."""

    def test_a_single_profile_cluster_needs_no_lookup(self) -> None:
        with mock.patch.object(ev.subprocess, "run", side_effect=AssertionError("looked up a job")):
            self.assertEqual(ev.slurm_profile("horizon (horizon)", "105795", [POOL]).name, "horizon")

    def test_an_ended_job_falls_back_instead_of_ending_the_watch(self) -> None:
        pools = [Pool("amd-rtx", "slurm", {"login": "u@s3"}), Pool("rtx-small", "slurm", {"login": "u@s3"})]
        gone = subprocess.CompletedProcess([], 0, "", "slurm_load_jobs error: Invalid job id specified")
        with mock.patch.object(ev.subprocess, "run", lambda *a, **k: gone), mock.patch("sys.stderr"):
            self.assertEqual(ev.slurm_profile("stampede3 (amd-rtx, rtx-small)", "1", pools).name, "amd-rtx")
        sacct = subprocess.CompletedProcess([], 0, "rtx-small\n", "")
        with mock.patch.object(ev.subprocess, "run", lambda *a, **k: sacct):
            self.assertEqual(ev.slurm_profile("stampede3 (amd-rtx, rtx-small)", "1", pools).name, "rtx-small")


if __name__ == "__main__":
    unittest.main()
