"""Unit tests for `pls run --move` (run all script tests: pls test-scripts)."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RES))
import move

move.ev._worktree_env()  # its import runs git, which a test's mocked subprocess would answer

LAUNCH = [
    "--holder", "s", "--on", "c112-022:3", "--wait", "--detach", "--stall", "45m", "--wt", "agile",
    "hcrl_isaaclab:scripts/train.py", "--", "--task", "Crab-Agile-v0", "--run_name", "slot-sgs",
    "--max_iterations", "3000",
]  # fmt: skip
LOG = "\x1b[1m wandb: View run at https://wandb.ai/ent/proj/runs/ab12cd34\n Learning iteration 1200/3000\n"


class HelperTest(unittest.TestCase):
    def test_split_launch_finds_the_script_before_the_dashes(self) -> None:
        opts, script, args = move.split_launch(LAUNCH)
        self.assertEqual(script, "hcrl_isaaclab:scripts/train.py")
        self.assertEqual(args[:2], ["--task", "Crab-Agile-v0"])
        self.assertEqual(opts[-2:], ["--wt", "agile"])

    def test_a_recorded_launch_with_the_removed_project_option_still_relaunches(self) -> None:
        opts, script, args = move.split_launch([
            "--holder",
            "S",
            "--project",
            "chan_1",
            "train.py",
            "--",
            "--project",
            "x",
        ])
        self.assertEqual((opts, script, args), (["--holder", "S"], "train.py", ["--project", "x"]))

    def test_card_selection_wt_and_detach_go_the_rest_stays_in_order(self) -> None:
        opts, _, _ = move.split_launch(LAUNCH)
        self.assertEqual(move.drop_card_selection(opts), ["--holder", "s", "--stall", "45m"])
        self.assertEqual(move.drop_card_selection(["--any", "--pool", "a", "--wait", "4h", "--x"]), ["--x"])

    def test_previous_resume_arguments_are_dropped_in_both_forms(self) -> None:
        args = [
            "--task",
            "T",
            "--load_run",
            "u",
            "--checkpoint=model_5.pt",
            "--resume",
            "True",
            "--max_iterations",
            "9",
        ]
        self.assertEqual(move.drop_resume(args), ["--task", "T"])

    def test_progress_reads_the_last_url_and_iteration_through_color_codes(self) -> None:
        self.assertEqual(move.progress(LOG), ("https://wandb.ai/ent/proj/runs/ab12cd34", 1200, 3000))
        self.assertIsNone(move.progress("Learning iteration 3/10"), "no W&B run yet")
        forge = (
            "wandb: View run at https://forge.coreweave.com/wandb/ent/proj/runs/ug5vpkfc\n Learning iteration 159/600\n"
        )
        self.assertEqual(move.progress(forge), ("https://forge.coreweave.com/wandb/ent/proj/runs/ug5vpkfc", 159, 600))

    def test_a_checkpoint_counts_once_its_size_holds_over_a_poll(self) -> None:
        sizes = iter([{1000: 5}, {1000: 5, 1200: 10}, {1000: 5, 1200: 20}, {1000: 5, 1200: 20}])
        with (
            mock.patch.object(move, "wandb_checkpoints", lambda url: next(sizes)),
            mock.patch.object(move.time, "sleep"),
        ):
            self.assertEqual(move.wait_checkpoint("u", 1000, move.time.monotonic() + 60), 1200)

    def test_no_new_checkpoint_before_the_deadline_gives_none(self) -> None:
        with mock.patch.object(move, "wandb_checkpoints", lambda url: {1000: 5}), mock.patch.object(move.time, "sleep"):
            self.assertIsNone(move.wait_checkpoint("u", 1000, move.time.monotonic() - 1))


class ResumeCheckTest(unittest.TestCase):
    """A relaunch resumes from its checkpoint, on any staged tree, or is reported."""

    def test_the_load_run_url_is_the_wandb_ai_form_any_tree_reads(self) -> None:
        forge = "https://forge.coreweave.com/wandb/ent/T1_CubePush/runs/h6xurb2x"
        self.assertEqual(move.load_run_url(forge), "https://wandb.ai/ent/T1_CubePush/runs/h6xurb2x")
        self.assertEqual(move.load_run_url("https://wandb.ai/e/p/runs/abc"), "https://wandb.ai/e/p/runs/abc")

    def confirm(self, log: str) -> str:
        st = move.ev.Stage(move.ev.Target("horizon", "slurm", "c1", 0, "u@l", "/w", "/w/a"))
        with mock.patch.object(move, "read_stage", lambda stage, rel: log):
            return move.confirm(st, 1000, time.monotonic() + 0.05, poll_s=0.01)

    def test_a_relaunch_that_starts_over_is_reported_at_once(self) -> None:
        verdict = self.confirm("Learning iteration 0/600\nLearning iteration 1/600\n")
        self.assertEqual(verdict, "restarted from iteration 0: model_1000.pt was not loaded")

    def test_a_relaunch_that_loaded_its_checkpoint_confirms(self) -> None:
        self.assertEqual(self.confirm("Learning iteration 1000/1600\nLearning iteration 1001/1600\n"), "ok")
        self.assertEqual(self.confirm("Learning iteration 1000/1600\n"), "timeout")


class PinTest(unittest.TestCase):
    def test_pin_checks_out_the_recorded_commit_not_the_current_head(self) -> None:
        import subprocess

        root = Path(tempfile.mkdtemp())
        repo = root / "resources" / "ssti_tasks"
        repo.mkdir(parents=True)

        def git(*a: str) -> str:
            env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                   "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin"}  # fmt: skip
            return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True,
                                  env=env).stdout.strip()  # fmt: skip

        git("init", "-q")
        (repo / "f").write_text("ran")
        git("add", "f")
        git("commit", "-qm", "ran")
        ran = git("rev-parse", "HEAD")
        (repo / "f").write_text("later")
        git("commit", "-qam", "later")
        refs = {"pls_refs": {"value": {"repos": {"ssti_tasks": {"commit": ran, "dirty": 0}}, "tree": "", "wt": ""}}}
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: json.dumps(refs)),
            mock.patch.object(move.ev, "local_workspace", lambda: str(root)),
            mock.patch.object(move.ev, "local_code", lambda ws, wt: {"ssti_tasks": str(repo)}),
        ):
            wt, made = move.pin_code(None, "move-t")
        pinned = repo / "worktrees" / "move-t"
        self.assertEqual((wt, (pinned / "f").read_text()), ("move-t", "ran"), "the code the run ran, not HEAD")
        move.unpin(made)
        self.assertFalse(pinned.exists())

    def test_a_run_whose_set_is_gone_is_pinned_at_its_commits(self) -> None:
        refs = {"pls_refs": {"value": {"repos": {"ssti_tasks": {"commit": "abc", "dirty": 0}}, "wt": "resume-1"}}}

        def local_code(ws: str, wt: str) -> dict[str, str]:
            if wt:
                raise SystemExit(f"[res] --wt {wt}: no repo under {ws}/resources has worktrees/{wt}")
            return {"ssti_tasks": "/w/resources/ssti_tasks"}

        added = []
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: json.dumps(refs) if rel.endswith("yaml") else "[]"),
            mock.patch.object(move.ev, "local_workspace", lambda: "/w"),
            mock.patch.object(move.ev, "local_code", local_code),
            mock.patch.object(move.subprocess, "run", lambda cmd, **k: added.append(cmd) or mock.Mock(returncode=0)),
        ):
            self.assertEqual(move.pin_code(None, "recorder-r")[0], "recorder-r")
        self.assertEqual(added[0][-2:], ["/w/resources/ssti_tasks/worktrees/recorder-r", "abc"])

    def test_a_recorded_library_repo_is_pinned_when_only_its_worktree_is_gone(self) -> None:
        ran = {"robot_rl": {"commit": "abc", "dirty": 0}, "hcrl_retargeting": {"commit": "def", "dirty": 0}}
        files = {"wandb_config.yaml": json.dumps({"pls_refs": {"value": {"repos": ran, "tree": "", "wt": "feat"}}})}
        tried = []
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(move.ev, "local_workspace", lambda: "/m"),
            mock.patch.object(move.ev, "local_code", lambda ws, wt: {"robot_rl": "/m/resources/robot_rl"}),
            mock.patch.object(move.subprocess, "run", lambda cmd, **kw: tried.append(cmd) or mock.Mock(returncode=0)),
        ):
            move.pin_code(None, "move-t")
        self.assertEqual([c[-1] for c in tried], ["abc", "def"])

    def test_a_wt_run_staged_into_a_tree_is_pinned_at_its_commits_not_left_on_the_default_tree(self) -> None:
        refs = {"pls_refs": {"value": {"repos": {"ssti_tasks": {"commit": "abc", "dirty": 0}},
                                       "tree": "res-eval-516913856d", "wt": "bl-fz-lift"}}}  # fmt: skip
        files = {"wandb_config.yaml": json.dumps(refs),
                 "pls_argv.json": json.dumps(["--wt", "bl-fz-lift", "--on", "horizon", "train.py", "--", "--task", "T"])}  # fmt: skip
        tried = []
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(move.ev, "local_workspace", lambda: "/m"),
            mock.patch.object(move.ev, "local_code", lambda ws, wt: {"ssti_tasks": "/m/resources/ssti_tasks"}),
            mock.patch.object(move.subprocess, "run", lambda cmd, **kw: tried.append(cmd) or mock.Mock(returncode=0)),
        ):
            wt, _ = move.pin_code(None, "move-t")
        self.assertEqual(wt, "move-t", "a --wt run relaunches on worktrees at its recorded commits")
        self.assertEqual(tried[0][-1], "abc")

    def test_a_run_recorded_under_a_renamed_task_repo_is_pinned_in_its_successor(self) -> None:
        ran = {"hhlm_tasks": {"commit": "abc", "dirty": 0}}
        files = {"wandb_config.yaml": json.dumps({"pls_refs": {"value": {"repos": ran, "tree": "", "wt": ""}}})}
        tried = []
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(move.ev, "local_workspace", lambda: "/m"),
            mock.patch.object(
                move.ev, "local_code", lambda ws, wt: {"fbexplore_tasks": "/m/resources/fbexplore_tasks"}
            ),
            mock.patch.object(move.subprocess, "run", lambda cmd, **kw: tried.append(cmd) or mock.Mock(returncode=0)),
        ):
            move.pin_code(None, "move-t")
        self.assertEqual(tried[0][2], "/m/resources/fbexplore_tasks")
        self.assertEqual(tried[0][-1], "abc")

    def test_the_asset_repos_a_run_shipped_are_pinned_with_its_code(self) -> None:
        ran = {"ssti_tasks": {"commit": "abc", "dirty": 0}, "hcrl_robots": {"commit": "def", "dirty": 0}}
        files = {"wandb_config.yaml": json.dumps({"pls_refs": {"value": {"repos": ran, "tree": "", "wt": ""}}})}
        tried = []
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: files.get(rel)),
            mock.patch.object(move.ev, "local_workspace", lambda: "/m"),
            mock.patch.object(move.ev, "local_code", lambda ws, wt: {"ssti_tasks": "/m/resources/ssti_tasks"}),
            mock.patch.object(move.subprocess, "run", lambda cmd, **kw: tried.append(cmd) or mock.Mock(returncode=0)),
        ):
            move.pin_code(None, "move-t")
        self.assertEqual([c[-1] for c in tried], ["abc", "def"], "a relaunch keeps the robot files it trained with")

    def test_only_a_tree_launch_reuses_its_tree(self) -> None:
        refs = {"pls_refs": {"value": {"repos": {"ssti_tasks": {"commit": "abc", "dirty": 0}}, "tree": "t1", "wt": ""}}}
        files = {"wandb_config.yaml": json.dumps(refs),
                 "pls_argv.json": json.dumps(["--tree", "t1", "--on", "horizon", "train.py", "--", "--task", "T"])}  # fmt: skip
        with mock.patch.object(move, "read_stage", lambda st, rel: files.get(rel)):
            self.assertEqual(move.pin_code(None, "move-t"), ("", []))

    def test_a_run_with_uncommitted_changes_cannot_be_pinned(self) -> None:
        refs = {"pls_refs": {"value": {"repos": {"ssti_tasks": {"commit": "abc", "dirty": 2}}, "tree": "", "wt": ""}}}
        with (
            mock.patch.object(move, "read_stage", lambda st, rel: json.dumps(refs)),
            mock.patch.object(move.ev, "local_workspace", lambda: "/nowhere"),
            mock.patch.object(move.ev, "local_code", lambda ws, wt: {"ssti_tasks": "/nowhere/resources/ssti_tasks"}),
            self.assertRaises(SystemExit) as ctx,
        ):
            move.pin_code(None, "move-t")
        self.assertIn("uncommitted", str(ctx.exception.code))


class RelaunchTest(unittest.TestCase):
    def test_the_relaunch_returns_at_start_since_the_move_confirms_it(self) -> None:
        out = subprocess.CompletedProcess([], 0, "", "[res] started detached on h:gpu0 (stage /s/b2)\n")
        with mock.patch.object(move.subprocess, "run", lambda cmd, **kw: self.__dict__.update(cmd=cmd) or out):
            self.assertEqual(move.relaunch(["--holder", "s"], "train.py", ["--task", "T"], "L", ""), (0, "/s/b2"))
        i = self.cmd.index("train.py")
        self.assertIn("--no-watch", self.cmd[:i])

    def test_a_gpus_relaunch_claims_the_nodes_cards_and_waits_for_them_to_drain(self) -> None:
        out = subprocess.CompletedProcess([], 0, "", "[res] started detached on h:gpu0 (stage /s/b2)\n")
        opts = ["--holder", "s", "--on", "c102-015:1", "--gpus", "4"]
        with mock.patch.object(move.subprocess, "run", lambda cmd, **kw: self.__dict__.update(cmd=cmd) or out):
            move.relaunch(opts, "train.py", [], "", "", on="c115-003:2", gpus=4)
        head = self.cmd[: self.cmd.index("train.py")]
        self.assertEqual(head[-8:], ["--on", "c115-003:2", "--gpus", "4", "--wait", "10m", "--detach", "--no-watch"])
        self.assertNotIn("--lease", head)
        self.assertEqual(head.count("--on"), 1, "the launch's own --on is replaced")


class MultiCardMoveTest(unittest.TestCase):
    """A --gpus run: every card's lease records its one stage, and the move carries all of them."""

    def setUp(self) -> None:
        self.base = MoveTest(methodName="run")
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        b = self.base
        b.lease.stages = ["/s/a1"]
        b.leases.append(SimpleNamespace(id="old2", stages=["/s/a1"], stage="/s/a1", cpus=0))
        b.files["pls_argv.json"] = json.dumps(["--on", "c102-015:100695", "--gpus", "2", *LAUNCH[2:]])
        self.claims = []
        for p in (
            mock.patch.object(move.ev, "resolve_on", lambda spec, pools: spec, create=True),
            mock.patch("res.claim", lambda ns, pools: self.claims.append(ns) or ([], [])),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_a_same_node_move_keeps_every_cards_lease_and_relaunches_on_the_node(self) -> None:
        self.assertEqual(move.cmd_move("old", "s", "same", 60, 60, [], watch=False), 0)
        self.assertEqual(self.base.stops, [True])
        self.assertEqual(self.base.places, [("", "c102-015:100695", 2)])
        self.assertEqual(self.claims, [], "its own cards, kept: nothing to claim")

    def test_a_move_to_another_node_claims_its_cards_first(self) -> None:
        self.assertEqual(move.cmd_move("old", "s", "c115-003:102476", 60, 60, [], watch=False), 0)
        [ns] = self.claims
        self.assertEqual((ns.count, ns.within, ns.one_host), (2, "c115-003:102476", True))
        self.assertEqual(self.base.stops, [False], "the old node's cards are released")
        self.assertEqual(self.base.places, [("", "c115-003:102476", 2)])

    def test_refusals_leave_the_run_alone(self) -> None:
        for name, setup, to, why in (
            ("a lease target", lambda: None, "lease:abc", "not to one lease"),
            ("a card count the leases do not match", lambda: self.base.leases.pop(), "same", "--gpus 2"),
            ("a card that also records another run",
             lambda: setattr(self.base.leases[-1], "stages", ["/s/a1", "/s/x"]), "same", "several runs"),
        ):  # fmt: skip
            with self.subTest(name):
                setup()
                with self.assertRaises(SystemExit) as ctx:
                    move.cmd_move("old", "s", to, 60, 60, [], watch=False)
                self.assertIn(why, str(ctx.exception.code))
                self.assertEqual((self.base.stops, self.base.launches), ([], []))
                self.setUp()


class MoveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lease = SimpleNamespace(id="old", stages=["/s/a1"], stage="/s/a1", cpus=0)
        self.warmup = 0
        self.files = {"pls_argv.json": json.dumps(LAUNCH), "log": LOG}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patches = [
            mock.patch.object(move.ls, "STORE", Path(tmp.name) / "leases.json"),
            mock.patch("resume.EVENTS", Path(tmp.name) / "events.jsonl"),
            mock.patch.object(move.ev, "_lease_card", lambda i, h, p: ("pool", "host", 0, "", "uuid")),
            mock.patch.object(move.ev, "make_target", lambda *a: SimpleNamespace(kind="ssh")),
            mock.patch.object(move.ev, "check_free_disk", lambda t, pool: None),
            mock.patch.object(move.ev, "Stage", lambda t: SimpleNamespace(t=t, dir="")),
            mock.patch.object(move, "read_stage", lambda st, rel: self.files.get(rel)),
            mock.patch.object(move, "pin_code", lambda st, tag: ("move-x", [])),
            mock.patch.object(move, "wandb_checkpoints", lambda url: {1000: 5}),
            mock.patch.object(move, "wait_checkpoint", lambda url, after, dl: 1250),
            mock.patch.object(move, "resume_warmup", lambda url: self.warmup),
            mock.patch.object(move, "keep_physics", lambda args, url: args),
            mock.patch.object(move, "confirm", lambda st, past, dl: "ok"),
            mock.patch.object(move.ls, "is_cpu", lambda x: False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        store = mock.MagicMock()
        self.leases = [self.lease]
        store.__enter__.return_value = self.leases
        lock = mock.patch.object(move.ls, "locked_store", lambda: store)
        lock.start()
        self.addCleanup(lock.stop)
        self.stops, self.launches, self.places = [], [], []
        stop = mock.patch.object(
            move.ev, "cmd_stop", lambda i, h, p, keep_lease=False: self.stops.append(keep_lease) or 0
        )
        go = mock.patch.object(
            move,
            "relaunch",
            lambda o, s, a, lid, wt, on="", gpus=1: (
                self.launches.append((o, s, a, lid, wt)) or self.places.append((lid, on, gpus)) or (0, "/s/b2")
            ),
        )
        self.watched, self.armed, self.verdict = [], [], 0
        watch = mock.patch.object(
            move.follow, "watch", lambda st, run, tot, lbl, **kw: self.watched.append((run, tot)) or self.verdict
        )
        arm = mock.patch.object(
            move.follow, "arm_recorder", lambda run, h, wt, pools, **k: self.armed.append(run) or ("a40", "/rec")
        )
        note = mock.patch.object(move.follow, "_probe", lambda st, cmd: "")
        for p in (stop, go, watch, arm, note):
            p.start()
            self.addCleanup(p.stop)

    def test_a_same_card_move_keeps_the_lease_and_resumes_with_the_remaining_budget(self) -> None:
        self.assertEqual(move.cmd_move("old", "s", "same", 60, 60, []), 0)
        self.assertEqual(self.stops, [True], "the card stays leased between stop and relaunch")
        [(_, script, args, lease_id, wt)] = self.launches
        self.assertEqual((script, lease_id, wt), ("hcrl_isaaclab:scripts/train.py", "old", "move-x"))
        self.assertEqual(args[-6:], ["--load_run", "https://wandb.ai/ent/proj/runs/ab12cd34", "--checkpoint",
                                     "model_1250.pt", "--max_iterations", "1750"])  # fmt: skip
        self.assertEqual(args.count("--max_iterations"), 1, "the launch's own budget is replaced, not doubled")

    def test_the_moved_run_is_watched_to_its_end_unless_no_watch(self) -> None:
        self.verdict = 7
        self.assertEqual(move.cmd_move("old", "s", "same", 60, 60, []), 7, "the watch's verdict is the move's exit")
        self.assertEqual(self.watched, [("ent/proj/ab12cd34", 3000)])
        self.assertEqual(move.cmd_move("old", "s", "same", 60, 60, [], watch=False), 0)
        self.assertEqual(len(self.watched), 1)
        self.assertEqual(self.armed, [], "an in-process video run needs no recorder")

    def test_a_run_from_before_move_gets_its_by_hand_steps(self) -> None:
        self.files.pop("pls_argv.json")
        with self.assertRaises(SystemExit) as ctx:
            move.cmd_move("old", "s", "same", 60, 60, [], watch=False)
        steps = str(ctx.exception.code)
        for want in (
            "pls run --stop old --holder s --keep-lease",
            "--on lease:old --detach",
            "--load_run https://wandb.ai/ent/proj/runs/ab12cd34",
            "--max_iterations 3000-<k>",
            "background",
        ):
            self.assertIn(want, steps)  # fmt: skip
        self.assertEqual((self.stops, self.launches), ([], []))

    def test_a_moved_async_run_gets_a_recorder_for_its_new_wandb_run(self) -> None:
        self.files["pls_argv.json"] = json.dumps([*LAUNCH, "--video", "async"])
        move.cmd_move("old", "s", "same", 60, 60, [], watch=False)
        self.assertEqual(self.armed, ["ent/proj/ab12cd34"])
        self.files["pls_argv.json"] = json.dumps(["--no-recorder", *LAUNCH, "--video", "async"])
        move.cmd_move("old", "s", "same", 60, 60, [], watch=False)
        self.assertEqual(len(self.armed), 1, "--no-recorder on the launch carries over")

    def test_a_move_elsewhere_claims_the_target_before_stopping_and_releases_the_old_card(self) -> None:
        order = []
        with mock.patch.object(move, "target_lease", lambda to, i, h, p: order.append("claim") or "new"):
            self.stops.clear()
            self.assertEqual(move.cmd_move("old", "s", "c107-026:1", 60, 60, []), 0)
        self.assertEqual((order, self.stops, self.launches[0][3]), (["claim"], [False], "new"))

    def test_an_off_policy_resume_keeps_every_update_it_had_left(self) -> None:
        self.warmup = 500
        self.assertEqual(move.cmd_move("old", "s", "same", 60, 60, []), 0)
        args = self.launches[0][2]
        self.assertEqual(args[args.index("--max_iterations") + 1], "1750", "3000 - 1250; the warm-up comes on top")

    def test_refusals_leave_the_run_alone(self) -> None:
        cases = {
            "predates --move": lambda: self.files.pop("pls_argv.json"),
            "train.py": lambda: self.files.update({"pls_argv.json": json.dumps(["--holder", "s", "probe.py", "--"])}),
            "not logged": lambda: self.files.update({"log": "booting"}),
        }
        for says, make in cases.items():
            with self.subTest(says=says):
                saved = dict(self.files)
                make()
                with self.assertRaises(SystemExit) as ctx:
                    move.cmd_move("old", "s", "same", 60, 60, [])
                self.assertIn(says, str(ctx.exception.code))
                self.assertEqual((self.stops, self.launches), ([], []))
                self.files.clear()
                self.files.update(saved)

    def test_code_that_cannot_be_rebuilt_is_refused_before_anything_stops(self) -> None:
        def dirty(st: object, tag: str) -> None:
            raise SystemExit("[move] the run shipped uncommitted changes in ssti_tasks, so its code cannot be rebuilt")

        with mock.patch.object(move, "pin_code", dirty), self.assertRaises(SystemExit) as ctx:
            move.cmd_move("old", "s", "same", 60, 60, [])
        self.assertIn("cannot be rebuilt", str(ctx.exception.code))
        self.assertEqual((self.stops, self.launches), ([], []))

    def test_the_pinned_worktrees_go_even_when_the_move_fails(self) -> None:
        removed = []
        with (
            mock.patch.object(move, "pin_code", lambda st, tag: ("move-x", [("main", "wt")])),
            mock.patch.object(move, "unpin", removed.extend),
            mock.patch.object(move, "wait_checkpoint", lambda url, after, dl: None),
            self.assertRaises(SystemExit),
        ):
            move.cmd_move("old", "s", "same", 60, 60, [])
        self.assertEqual(removed, [("main", "wt")])

    def test_a_full_disk_on_the_target_stops_nothing_even_when_it_fills_during_the_wait(self) -> None:
        for readings in ([False], [True, False]):
            left = list(readings)

            def check(t: object, pool: object, left: list = left) -> None:
                if not left.pop(0):
                    raise SystemExit("[res] host has 1.0 GB free")

            with (
                self.subTest(readings=readings),
                mock.patch.object(move.ev, "check_free_disk", check),
                self.assertRaises(SystemExit) as ctx,
            ):
                move.cmd_move("old", "s", "same", 60, 60, [])
            self.assertIn("1.0 GB free; the run keeps going", str(ctx.exception.code))
            self.assertEqual((left, self.stops, self.launches), ([], [], []))

    def test_no_checkpoint_in_time_stops_nothing(self) -> None:
        with mock.patch.object(move, "wait_checkpoint", lambda url, after, dl: None), self.assertRaises(SystemExit):
            move.cmd_move("old", "s", "same", 60, 60, [])
        self.assertEqual((self.stops, self.launches), ([], []))


class DropEndedTest(unittest.TestCase):
    def test_a_lease_that_ran_an_earlier_run_keeps_only_its_live_one(self) -> None:
        t = move.ev.Target("horizon", "slurm", "c1", 2, "u@login", "/w", "/s", job="5", uuid="g")
        ended = {"/s/res-eval/teacher"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(move.ls, "STORE", Path(tmp) / "leases.json"):
            with move.ls.locked_store() as leases:
                leases.append(move.ls.Lease("a1", "k", "c1:2", "horizon", "Baseline", stage="/s/res-eval/student",
                                            stages=["/s/res-eval/teacher", "/s/res-eval/student"]))  # fmt: skip
            sh = lambda st, cmd: 0 if any(d in cmd for d in ended) else 1  # noqa: E731
            with mock.patch.object(move.ev.Stage, "sh", sh), mock.patch("sys.stderr"):
                move.drop_ended("a1", t)
            with move.ls.locked_store() as leases:
                [x] = leases
        self.assertEqual((x.stages, x.stage), (["/s/res-eval/student"], "/s/res-eval/student"))


if __name__ == "__main__":
    unittest.main()
