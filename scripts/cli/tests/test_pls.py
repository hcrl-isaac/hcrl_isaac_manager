"""`pls` (src/hcrl_cli): verb dispatch, argument pass-through, pickers, setup gating, packaging and install.sh.

Every process step is stubbed: nothing is installed, probed or launched.
"""

import os
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from hcrl_cli import cli, infra, launch, workspace
from hcrl_cli.proc import VENV_PY

cli.CLOUD_MARKER = Path(
    "/nonexistent/CLOUD"
)  # every test runs as on a workspace machine unless it marks the venv as a cloud one


class HandoffError(Exception):
    """Raised by the stubbed handoff so a test sees the final command instead of an exec."""

    def __init__(self, cmd: Sequence[str], env: dict[str, str] | None) -> None:
        super().__init__(cmd)
        self.cmd, self.env = list(cmd), env or {}


def _handoff(cmd: Sequence[str], *, echo: bool = False, env: dict[str, str] | None = None) -> None:
    raise HandoffError(cmd, env)


def _done(code: int = 0, stdout: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout=stdout)


class PassThroughTest(unittest.TestCase):
    def _pls(self, *argv: str) -> tuple[HandoffError, mock.Mock]:
        with (
            mock.patch.object(infra, "handoff", _handoff),
            mock.patch.object(workspace, "handoff", _handoff),
            mock.patch("os.chdir") as chdir,
            self.assertRaises(HandoffError) as ctx,
        ):
            cli.main(list(argv))
        return ctx.exception, chdir

    def test_verb_args_reach_the_script_verbatim_including_a_literal_double_dash(self) -> None:
        for argv in (["--json"], ["--help"], ["claim", "--any", "--holder", "me", "--", "x"]):
            h, chdir = self._pls("res", *argv)
            self.assertEqual(h.cmd, ["python3", "scripts/cluster/res/res.py", *argv])
            chdir.assert_called_once_with(cli.ROOT)

    def test_sync_and_new_take_their_positional(self) -> None:
        self.assertEqual(self._pls("sync", "hcrl2", "--dry-run")[0].cmd[2:], ["hcrl2", "--dry-run"])
        self.assertEqual(self._pls("new", "foo")[0].cmd, [VENV_PY, "scripts/new_tasks.py", "foo"])

    def test_missing_positional_and_extra_args_are_refused(self) -> None:
        for argv in (["sync"], ["new"], ["new", "a", "b"], ["setup", "x"]):
            with self.subTest(argv=argv), mock.patch("os.chdir"), self.assertRaises(SystemExit) as ctx:
                cli.main(argv)
            self.assertNotEqual(ctx.exception.code, 0)

    def test_test_defaults_to_the_core_repo_and_carries_only_the_exit_status_plugin(self) -> None:
        plugins = str(Path(workspace.__file__).resolve().parent / "pytest_plugins")
        self.assertTrue(Path(plugins, "pls_exit_status.py").is_file())
        with mock.patch.object(workspace.Path, "is_dir", return_value=True):
            h, chdir = self._pls("test")
            # Kit, launched by a repo's conftest, exits 0: the plugin keeps pytest's own exit status
            self.assertEqual(h.cmd[1:], ["-m", "pytest", "-p", "pls_exit_status", "-m", "not gpu"])
            self.assertEqual(h.env["PYTHONPATH"], plugins)
            chdir.assert_called_with(cli.ROOT / "resources" / "hcrl_isaaclab")  # after the CLI's own chdir to ROOT
            h, _ = self._pls("test", "ssti_tasks", "-k", "walk")
            self.assertEqual(h.cmd[-2:], ["-k", "walk"])
            h, chdir = self._pls("test", "-k", "walk")  # options alone go to the default repo
            self.assertEqual(h.cmd[-2:], ["-k", "walk"])
            chdir.assert_called_with(cli.ROOT / "resources" / "hcrl_isaaclab")  # after the CLI's own chdir to ROOT

    def test_test_caps_numeric_threads_and_keeps_a_callers_own(self) -> None:
        with (
            mock.patch.object(workspace.Path, "is_dir", return_value=True),
            mock.patch("os.nice") as nice,
            mock.patch.dict(os.environ, {"MKL_NUM_THREADS": "2"}),
        ):
            h, _ = self._pls("test")
        nice.assert_called_once_with(10)
        self.assertEqual((h.env["OMP_NUM_THREADS"], h.env["OPENBLAS_NUM_THREADS"]), ("4", "4"))
        self.assertEqual(h.env["MKL_NUM_THREADS"], "2", "a value the caller set wins")

    def test_test_runs_a_worktree_set_from_the_repos_worktree(self) -> None:
        fake = types.ModuleType("worktree_env")
        fake.select = mock.Mock(return_value=("/w/mbrl:/w/core", "/w/core", ["mbrl_tasks", "hcrl_isaaclab"]))
        fake.resolve = mock.Mock(return_value=({"mbrl_tasks": "/w/mbrl", "hcrl_isaaclab": "/w/core"}, []))
        fake.deploy_env = mock.Mock(return_value={"BOOSTER_DEPLOY_ROOT": "/w/deploy"})
        fake.LEGACY_REPOS = {}
        with (
            mock.patch.dict(sys.modules, {"worktree_env": fake}),
            mock.patch.object(workspace.Path, "is_dir", return_value=True),
            mock.patch("sys.stderr"),
        ):
            h, chdir = self._pls("test", "mbrl_tasks", "--wt", "world-model-rl", "-k", "legible")
        fake.select.assert_called_once_with("world-model-rl")
        chdir.assert_called_with(Path("/w/mbrl"))
        self.assertEqual(h.env["BOOSTER_DEPLOY_ROOT"], "/w/deploy")
        plugins = str(Path(workspace.__file__).resolve().parent / "pytest_plugins")
        self.assertEqual((h.env["PYTHONPATH"], h.cmd[-2:]), (f"{plugins}:/w/mbrl:/w/core", ["-k", "legible"]))

    def test_test_by_a_repos_old_name_runs_the_sets_worktree_not_the_retired_checkout(self) -> None:
        fake = types.ModuleType("worktree_env")
        fake.select = mock.Mock(return_value=("/w/fb", "/m/core", ["fbexplore_tasks"]))
        fake.resolve = mock.Mock(return_value=({"fbexplore_tasks": "/w/fb"}, ["fbexplore_tasks"]))
        fake.LEGACY_REPOS = {"hhlm_tasks": "fbexplore_tasks"}
        fake.deploy_env = mock.Mock(return_value={})
        with (
            mock.patch.dict(sys.modules, {"worktree_env": fake}),
            mock.patch.object(workspace.Path, "is_dir", return_value=True),
            mock.patch("sys.stderr"),
        ):
            _, chdir = self._pls("test", "hhlm_tasks", "--wt", "feat")
        chdir.assert_called_with(Path("/w/fb"))

    def test_test_help_prints_usage_and_an_unknown_repo_is_refused(self) -> None:
        with mock.patch("builtins.print") as out:
            cli.main(["test", "--help"])
        self.assertIn("--wt <set>", out.call_args[0][0])
        with mock.patch("os.chdir"), self.assertRaises(SystemExit) as ctx:
            cli.main(["test", "no_such_tasks"])
        self.assertIn("no repo no_such_tasks", str(ctx.exception.code))

    def test_vscode_no_kit_skips_the_isaac_boot(self) -> None:
        for flag in ("no-kit", "--no-kit"):
            self.assertEqual(self._pls("vscode", flag)[0].cmd, [VENV_PY, "scripts/tools/setup_vscode.py", "--no-kit"])

    def test_no_verb_prints_help_and_an_unknown_verb_fails(self) -> None:
        for argv in ([], ["frobnicate"]):
            with self.subTest(argv=argv), mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(argv)
                self.assertEqual(ctx.exception.code, 2)


class ClusterVerbTest(unittest.TestCase):
    """connect/disconnect/shell/stage/jobs/res hold|drop/setup --on: every cluster named with --on, pickers otherwise."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        configs = Path(self.tmp.name, "scripts/cluster/config")
        for name in ("delta", "horizon"):
            (configs / name).mkdir(parents=True)
            (configs / name / ".env.cluster").touch()
        (configs / "half-made").mkdir()  # no .env.cluster: not a profile
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, cwd)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CLUSTER", None)
        self.connect_patch = mock.patch.object(infra, "_connected")
        self.connect_patch.start()
        self.addCleanup(mock.patch.stopall)

    def _call(
        self, fn: Callable[[list[str]], None], args: list[str], picks: Sequence[str] = ()
    ) -> tuple[HandoffError, list[str]]:
        picks = list(picks)
        with (
            mock.patch.object(infra, "handoff", _handoff),
            mock.patch.object(infra, "ask_select", side_effect=lambda prompt, choices: picks.pop(0)) as ask,
            mock.patch.object(infra.subprocess, "run", return_value=_done()),
            self.assertRaises(HandoffError) as ctx,
        ):
            fn(args)
        return ctx.exception, [c.args[0] for c in ask.call_args_list]

    def _refused(self, fn: Callable[[list[str]], None], args: list[str], says: str) -> None:
        with mock.patch.object(infra, "handoff", _handoff), self.assertRaises(SystemExit) as ctx:
            fn(args)
        self.assertIn(says, str(ctx.exception.code))

    def test_connection_verbs_reach_the_dev_backend_for_that_cluster(self) -> None:
        for fn, backend_verb in ((infra.connect, "open"), (infra.disconnect, "close"), (infra.shell, "attach")):
            with self.subTest(fn=fn.__name__):
                h, asked = self._call(fn, ["--on", "delta"])
                self.assertEqual(
                    (h.cmd, h.env, asked), (["bash", infra.DEV_BACKEND, backend_verb], {"CLUSTER": "delta"}, [])
                )
        self._refused(infra.connect, ["--on", "ray"], "SLURM cluster profile")

    def test_stage_stages_lists_and_removes_trees(self) -> None:
        h, _ = self._call(infra.stage, ["--on=horizon", "feat", "robot_rl=main"])
        self.assertEqual(
            (h.cmd, h.env), (["bash", infra.DEV_BACKEND, "stage", "feat", "robot_rl=main"], {"CLUSTER": "horizon"})
        )
        h, _ = self._call(infra.stage, ["list", "--on", "horizon"])
        self.assertEqual(h.cmd, ["bash", infra.DEV_BACKEND, "trees"])
        h, _ = self._call(infra.stage, ["--on", "horizon", "rm", "t-1"])
        self.assertEqual(h.cmd, ["bash", infra.DEV_BACKEND, "trees", "rm", "t-1"])
        h, _ = self._call(infra.stage, ["--on", "horizon", "data"])
        self.assertEqual(h.cmd, ["bash", infra.DEV_BACKEND, "data"])

    def test_jobs_lists_follows_stops_and_kills(self) -> None:
        h, _ = self._call(infra.jobs, ["--on", "horizon"])
        self.assertEqual((h.cmd, h.env), ([infra.SLURM_BACKEND, "list"], {"CLUSTER": "horizon"}))
        h, _ = self._call(infra.jobs, ["--on", "horizon", "logs", "123", "-f"])
        self.assertEqual(h.cmd, [infra.SLURM_BACKEND, "logs", "123", "-f"])
        h, _ = self._call(infra.jobs, ["--on", "horizon", "kill", "--all"])
        self.assertEqual(h.cmd, ["bash", infra.DEV_BACKEND, "kill", "--all"])
        for sub in ("list", "logs", "stop"):
            with self.subTest(ray=sub):
                h, _ = self._call(infra.jobs, ["--on", "ray", sub, "x"])
                self.assertEqual((h.cmd, h.env), ([infra.RAY_BACKEND, sub, "x"], {}))
        self._refused(infra.jobs, ["--on", "ray", "kill"], "SLURM held node")

    def test_res_holds_drops_and_shows_a_clusters_node(self) -> None:
        h, _ = self._call(infra.res, ["hold", "--on", "delta"])
        self.assertEqual((h.cmd, h.env), (["bash", infra.DEV_BACKEND, "start"], {"CLUSTER": "delta"}))
        h, _ = self._call(infra.res, ["drop", "--on", "delta", "4242"])
        self.assertEqual(h.cmd, ["bash", infra.DEV_BACKEND, "stop", "4242"])
        self._refused(infra.res, ["drop", "--on", "delta"], "job id")
        h, _ = self._call(infra.res, ["status", "--on", "horizon", "--json"])
        self.assertEqual(h.cmd, [*infra.RES, "status", "--pool", "horizon", "--json"])
        h, _ = self._call(infra.res, ["claim", "--any"])
        self.assertEqual(h.cmd, [*infra.RES, "claim", "--any"])

    def test_a_missing_cluster_is_picked_and_an_unknown_one_refused(self) -> None:
        h, asked = self._call(infra.jobs, [], picks=["horizon"])
        self.assertEqual((h.env, asked), ({"CLUSTER": "horizon"}, ["pls jobs --on:"]))
        self._refused(infra.jobs, ["--on", "nope"], "not 'nope'")
        self._refused(infra.jobs, ["--on", "half-made"], "not 'half-made'")

    def test_an_exported_cluster_is_ignored(self) -> None:
        os.environ["CLUSTER"] = "delta"
        h, _ = self._call(infra.jobs, ["--on", "horizon"])
        self.assertEqual(h.env, {"CLUSTER": "horizon"})

    def test_setup_add_refuses_an_unknown_kind_or_an_unnamed_pool(self) -> None:
        self._refused(lambda a: infra.add_cluster("x", a), ["--kind", "k8s"], "not 'k8s'")
        self._refused(lambda a: infra.add_cluster("", a), ["--kind", "ssh", "--hosts", "a"], "name the pool")

    def test_setup_builds_a_clusters_image_or_adds_a_profile(self) -> None:
        with mock.patch.object(infra, "handoff", _handoff), mock.patch("os.chdir"):
            for argv, cmd, env in (
                (
                    ["setup", "--on", "delta", "--push-only"],
                    [infra.SLURM_BACKEND, "setup", "--push-only"],
                    {"CLUSTER": "delta"},
                ),
                (["setup", "--on", "ray"], [infra.RAY_BACKEND, "setup"], {}),
                (["setup", "--add", "x"], [infra.SLURM_BACKEND, "add", "x"], {}),
                (["setup", "--add", "delta", "--update"], [infra.SLURM_BACKEND, "add", "--update", "delta"], {}),
                (["setup", "--add", "x", "--kind", "slurm"], [infra.SLURM_BACKEND, "add", "x"], {}),
                (
                    ["setup", "--add", "box", "--kind", "ssh", "--hosts", "a,b", "--user", "u"],
                    [*infra.INVENTORY, "add", "box", "--kind", "ssh", "--hosts", "a,b", "--user", "u"],
                    {},
                ),
                (
                    ["setup", "--add=ray", "--kind=ray", "--address", "http://h:8265"],
                    [*infra.INVENTORY, "add", "ray", "--kind", "ray", "--address", "http://h:8265"],
                    {},
                ),
            ):
                with self.subTest(argv=argv), self.assertRaises(HandoffError) as ctx:
                    cli.main(argv)
                self.assertEqual((ctx.exception.cmd, ctx.exception.env), (cmd, env))

    def test_an_unconnected_cluster_asks_for_pls_connect_when_no_one_is_at_the_terminal(self) -> None:
        self.connect_patch.stop()
        down = _done(code=1)
        with (
            mock.patch.object(infra.subprocess, "run", return_value=down),
            mock.patch("sys.stdin.isatty", return_value=False),
            self.assertRaises(SystemExit) as ctx,
        ):
            infra._connected("horizon", "jobs")
        self.assertIn("pls connect --on horizon", str(ctx.exception.code))

    def test_the_retired_cluster_forms_name_their_replacement(self) -> None:
        for argv, says in (
            (["horizon", "develop", "open"], "pls connect --on horizon"),
            (["horizon", "develop", "start"], "pls res hold --on horizon"),
            (["horizon", "list"], "pls jobs --on horizon"),
            (["add", "x"], "pls setup --add x"),
            (["ray", "bench"], "pls run --on ray -- bench"),
            ([], "verb-first"),
        ):
            with self.subTest(argv=argv):
                self._refused(infra.cluster, argv, says)

    def test_a_worktree_without_profiles_uses_the_main_checkouts(self) -> None:
        main = Path(self.tmp.name, "main")
        (main / "scripts/cluster/config/stampede").mkdir(parents=True)
        (main / "scripts/cluster/config/stampede/.env.cluster").touch()
        Path(self.tmp.name, "wt").mkdir()
        os.chdir(Path(self.tmp.name, "wt"))
        found = subprocess.CompletedProcess([], 0, stdout=f"{main}/.git\n")
        with mock.patch.object(infra.subprocess, "run", return_value=found):
            self.assertEqual(infra.profiles(), ["stampede"])


class BatchTest(unittest.TestCase):
    """`pls run --on <cluster> --batch`: a SLURM batch job on a staged tree."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        Path(self.tmp.name, "scripts/cluster/config/delta").mkdir(parents=True)
        Path(self.tmp.name, "scripts/cluster/config/delta/.env.cluster").touch()
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, cwd)
        fake = types.ModuleType("worktree_env")
        fake.resolve = mock.Mock(
            return_value=({"robot_rl": "/w/robot_rl", "fbexplore_tasks": "/m/fbexplore_tasks"}, ["robot_rl"])
        )
        fake.RESOURCES_DIR, fake.note_unused = "/m", mock.Mock()
        self.note_unused = fake.note_unused
        self.run = mock.Mock(return_value=_done())
        for patch in (
            mock.patch.dict(sys.modules, {"worktree_env": fake}),
            mock.patch.dict(os.environ, {"WT": "stale"}),
            mock.patch.object(launch, "handoff", _handoff),
            mock.patch.object(launch.proc, "run", self.run),
            mock.patch("os.chdir"),
            mock.patch.object(infra, "_connected"),
            mock.patch("sys.stderr"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _pls(self, *argv: str) -> HandoffError:
        with self.assertRaises(HandoffError) as ctx:
            cli.main(["run", *argv])
        return ctx.exception

    def _refused(self, *argv: str) -> None:
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["run", *argv])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_batch_submits_train_on_the_profile(self) -> None:
        h = self._pls("--on", "delta", "--batch", "--", "train", "--task", "T")
        self.assertEqual((h.cmd, h.env), ([launch.SLURM_BACKEND, "job", "--", "--task", "T"], {"CLUSTER": "delta"}))
        h = self._pls("--on", "delta", "--batch", "--tree", "nightly", "--", "train")
        self.assertEqual(h.cmd, [launch.SLURM_BACKEND, "job", "--tree", "nightly", "--"])
        self.run.assert_not_called()

    def test_a_worktree_set_is_staged_as_its_own_tree_first(self) -> None:
        h = self._pls("--on", "delta", "--batch", "--wt", "feat", "--", "train", "--task", "T")
        self.run.assert_called_once_with(
            ["bash", launch.DEV_BACKEND, "stage", "feat", "robot_rl=/w/robot_rl"], env={"CLUSTER": "delta"}
        )
        self.assertEqual(h.cmd, [launch.SLURM_BACKEND, "job", "--tree", "feat", "--", "--task", "T"])
        used = {"robot_rl": "/w/robot_rl", "fbexplore_tasks": "/m/fbexplore_tasks"}
        self.note_unused.assert_called_once_with("/m", "feat", used, builds=False)

    def test_batch_runs_any_workspace_script_in_place_of_train(self) -> None:
        h = self._pls("--on", "delta", "--batch", "--", "census", "--n", "2")
        self.assertEqual(
            h.cmd,
            [
                launch.SLURM_BACKEND,
                "job",
                "--script",
                "/workspace/ext/hcrl_isaaclab/scripts/census.py",
                "--",
                "--n",
                "2",
            ],
        )
        Path(self.tmp.name, "resources", "robot_rl").mkdir(parents=True)
        with mock.patch.object(launch, "ROOT", Path(self.tmp.name)):
            h = self._pls("--on", "delta", "--batch", "--", "robot_rl/tools/eval.py")
        self.assertEqual(h.cmd[2:4], ["--script", "/workspace/ext/robot_rl/tools/eval.py"])

    def test_batch_needs_a_profile_a_workspace_script_and_no_card_options(self) -> None:
        self._refused("--on", "ray", "--batch", "--", "train")
        self._refused("--on", "nope", "--batch", "--", "train")
        self._refused("--on", "delta", "--batch", "--", "./scratch.py")
        self._refused("--on", "delta", "--batch", "--holder", "me", "--", "train")
        self._refused("--on", "delta", "--batch", "--tree", "t", "--wt", "feat", "--", "train")

    def test_batch_runs_a_command(self) -> None:
        h = self._pls("--on", "delta", "--batch", "--tree", "t", "--cmd", "--", "bash", "-c", "a 'b c'")
        self.assertEqual(h.cmd, [launch.SLURM_BACKEND, "job", "--tree", "t", "--cmd", "bash", "-c", "a 'b c'"])

    def test_a_cpu_only_profile_runs_batch_jobs_only(self) -> None:
        Path(self.tmp.name, "scripts/cluster/config/skx").mkdir()
        Path(self.tmp.name, "scripts/cluster/config/skx/.env.cluster").write_text(
            "export CLUSTER_CPU_ONLY=true  # skx\n"
        )
        self._pls("--on", "skx", "--batch", "--wt", "feat", "--cmd", "--", "python", "-m", "pkg")
        self.assertEqual(self.note_unused.call_args.kwargs, {"builds": True})
        self._refused("--on", "skx", "--holder", "me", "--", "census")
        with self.assertRaises(SystemExit) as ctx:
            infra.res(["hold", "--on", "skx"])
        self.assertIn("--batch", str(ctx.exception.code))

    def test_a_card_run_takes_a_staged_tree_but_not_with_a_worktree_set(self) -> None:
        h = self._pls("--on", "delta", "--tree", "t", "--holder", "me", "--", "census")
        self.assertEqual(h.cmd[h.cmd.index("--tree") + 1], "t")
        self.assertIn("--any", h.cmd)
        self._refused("--tree", "t", "--", "census")
        self._refused("--on", "ray", "--tree", "t", "--", "train")
        self._refused("--on", "delta", "--tree", "t", "--wt", "feat", "--", "census")

    def test_a_tree_script_may_name_a_repo_only_the_tree_has(self) -> None:
        h = self._pls("--on", "delta", "--tree", "t", "--holder", "me", "--", "hhlm_tasks:scripts/x.py")
        self.assertEqual(h.cmd[-2:], ["hhlm_tasks:scripts/x.py", "--"])


class RunTest(unittest.TestCase):
    """`pls run`: local runs, --wt, and the card and Ray targets."""

    def test_a_nearly_full_disk_refuses_runs_here_and_warns_when_low(self) -> None:
        def usage(free_gb: float) -> mock.Mock:
            return mock.Mock(return_value=types.SimpleNamespace(free=free_gb * 2**30))

        for argv in (["probe"], ["--on", "local:0", "--holder", "h", "--", "probe"]):
            with self.subTest(argv=argv), mock.patch.object(launch.shutil, "disk_usage", usage(5)):
                with self.assertRaises(SystemExit) as ctx:
                    launch.main(argv)
                self.assertIn("GB free", str(ctx.exception.code))
        with mock.patch.object(launch.shutil, "disk_usage", usage(30)), self.assertRaises(HandoffError):
            launch.main(["probe"])  # low but usable: warned, still run
        with mock.patch.object(launch.shutil, "disk_usage", usage(5)), self.assertRaises(HandoffError):
            launch.main(["--on", "ray", "--", "train"])  # not this machine

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        Path(self.tmp.name, "resources", "robot_rl").mkdir(parents=True)
        root = mock.patch.object(launch, "ROOT", Path(self.tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.select = mock.Mock(return_value=("", "/m/resources/hcrl_isaaclab", []))
        fake = types.ModuleType("worktree_env")
        fake.select = self.select
        fake.resolve = mock.Mock(return_value=({"robot_rl": "/w/robot_rl"}, ["robot_rl"]))
        fake.deploy_env = lambda wt: {"BOOSTER_DEPLOY_ROOT": "/w/deploy"} if wt else {}
        Path(self.tmp.name, "probe.py").touch()
        cwd = os.getcwd()
        os.chdir(self.tmp.name)  # where `pls` is started: local files resolve against it
        self.addCleanup(os.chdir, cwd)
        for patch in (
            mock.patch.dict(sys.modules, {"worktree_env": fake}),
            mock.patch.dict(os.environ, {"PYTHONPATH": "/x", "WT": "stale"}),
            # the disk guard reads this host's disk, which a CI runner may have little of
            mock.patch.object(launch.shutil, "disk_usage", mock.Mock(return_value=types.SimpleNamespace(free=2**40))),
            mock.patch.object(infra, "handoff", _handoff),
            mock.patch.object(launch, "handoff", _handoff),
            mock.patch("sys.stderr"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.chdir = mock.patch("os.chdir").start()
        self.addCleanup(mock.patch.stopall)

    def _pls(self, *argv: str) -> HandoffError:
        with self.assertRaises(HandoffError) as ctx:
            cli.main(["run", *argv])
        return ctx.exception

    def _refused(self, *argv: str) -> None:
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["run", *argv])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_a_bare_script_runs_here_on_the_main_checkouts(self) -> None:
        h = self._pls("train", "--task", "T", "--", "x")
        # a train run starts under the physics guard (python -c CODE train.py ...), which refuses unasked-for PhysX
        self.assertEqual(h.cmd[:2], [VENV_PY, "-c"])
        self.assertIn("resolved to PhysX", h.cmd[2])
        self.assertEqual(h.cmd[3:], ["/m/resources/hcrl_isaaclab/scripts/train.py", "--task", "T", "--", "x"])
        self.assertEqual((h.env["PYTHONPATH"], h.env["OMNI_KIT_ACCEPT_EULA"]), ("/x", "YES"))
        self.select.assert_called_once_with("")  # an exported WT selects nothing

    def test_wt_flag_selects_the_set_ahead_of_the_existing_pythonpath(self) -> None:
        self.select.return_value = ("/w/a:/w/b", "/w/core", ["a", "b"])
        h = self._pls("--wt", "feat", "--", "train")
        self.select.assert_called_once_with("feat")
        self.assertEqual((h.env["PYTHONPATH"], h.cmd[3]), ("/w/a:/w/b:/x", "/w/core/scripts/train.py"))
        self.assertEqual(h.env["BOOSTER_DEPLOY_ROOT"], "/w/deploy")

    def test_a_set_with_a_data_worktree_reads_it_through_a_resources_view(self) -> None:
        """hcrl_isaaclab finds data beside its checkout, so the run imports it from a view with the set's worktree."""
        resources = Path(self.tmp.name, "resources")
        for repo in ("hcrl_isaaclab", "hcrl_robots", "motion_datasets"):
            (resources / repo).mkdir()
        robots = resources / "hcrl_robots" / "worktrees" / "feat"
        robots.mkdir(parents=True)
        sys.modules["worktree_env"].RESOURCES_DIR = str(resources)
        sys.modules["worktree_env"].import_root = lambda root, repo: root
        sys.modules["worktree_env"].resolve.return_value = (
            {"hcrl_isaaclab": str(resources / "hcrl_isaaclab"), "hcrl_robots": str(robots)},
            ["hcrl_robots"],
        )
        self.select.return_value = (str(robots), str(resources / "hcrl_isaaclab"), ["hcrl_robots"])
        fake = mock.Mock()
        fake.local_data.return_value = {"hcrl_robots": str(robots)}
        views = Path(self.tmp.name, "views")
        with mock.patch.dict(sys.modules, {"evaluate": fake}), mock.patch.object(launch, "VIEWS", views):
            h = self._pls("--wt", "feat", "--", "train")
        view = views / "feat"
        self.assertEqual(os.readlink(view / "hcrl_robots"), str(robots), "the set's worktree, not resources/'s")
        self.assertEqual(os.readlink(view / "motion_datasets"), str(resources / "motion_datasets"))
        self.assertEqual(h.env["PYTHONPATH"].split(":")[0], str(view / "hcrl_isaaclab"), "imported through the view")
        self.assertEqual(h.cmd[3], f"{view}/hcrl_isaaclab/scripts/train.py")

    def test_a_set_without_data_worktrees_runs_as_before(self) -> None:
        fake = mock.Mock()
        fake.local_data.return_value = {}
        with mock.patch.dict(sys.modules, {"evaluate": fake}):
            h = self._pls("--wt", "feat", "--", "train")
            self.assertEqual(h.cmd[3], "/m/resources/hcrl_isaaclab/scripts/train.py")
            fake.local_data.reset_mock()
            self._pls("--", "train")
            fake.local_data.assert_not_called()

    def test_an_unknown_set_stops_before_launch(self) -> None:
        self.select.side_effect = SystemExit("[worktree] no repo has worktrees/nope; nothing to select")
        self._refused("--wt", "nope", "--", "train")

    def test_options_need_the_double_dash_and_card_options_need_a_card(self) -> None:
        self._refused("--wt", "feat", "train")
        self._refused("--holder", "me", "--", "train")
        self._refused("--on", "ray", "--holder", "me", "--", "train")
        self._refused("--on", "ray", "--cmd", "--", "nvidia-smi")
        self._refused("--on", "any", "--")

    def test_repo_and_local_files_run_here_as_on_a_card(self) -> None:
        h = self._pls("--wt", "feat", "--", "robot_rl/scripts/census.py", "--n", "1")
        self.assertEqual(h.cmd, [VENV_PY, "/w/robot_rl/scripts/census.py", "--n", "1"])
        self.assertEqual(self._pls("--", "robot_rl:scripts/x.py").cmd[1], "/w/robot_rl/scripts/x.py")
        self.assertEqual(
            self._pls("./probe.py", "a").cmd, [VENV_PY, str(Path(self.tmp.name, "probe.py").resolve()), "a"]
        )
        self._refused("missing.py")

    def test_a_command_runs_here_from_the_callers_cwd_with_the_venv_first(self) -> None:
        h = self._pls("--wt", "feat", "--cmd", "--", "nvidia-smi", "-L")
        self.assertEqual(h.cmd, ["nvidia-smi", "-L"])
        self.assertTrue(h.env["PATH"].startswith(f"{launch.ROOT / 'ilab'}/bin:"))
        self.chdir.assert_called_with(os.getcwd())
        self.select.assert_called_once_with("feat")

    def test_a_command_on_a_card_is_marked_for_the_backend(self) -> None:
        h = self._pls("--on", "any", "--holder", "me", "--cmd", "--", "bash", "-c", "nvidia-smi")
        self.assertEqual(
            h.cmd, [*launch.CARD_CMD, "--holder", "me", "--any", "--cmd", "bash", "--", "-c", "nvidia-smi"]
        )

    def test_card_targets_become_the_card_backends_selectors(self) -> None:
        for on, flags in (
            ("c571-003:3", ["--on", "c571-003:3"]),
            ("local:0", ["--on", "local:0"]),
            ("any", ["--any"]),
            ("lease:ab12cd", ["--lease", "ab12cd"]),
            ("delta", ["--any", "--pool", "delta"]),
        ):
            with self.subTest(on=on):
                h = self._pls("--on", on, "--holder", "me", "--checkpoint", "A=x", "--", "train", "--task", "T")
                expect = [*launch.CARD_CMD, "--holder", "me", "--checkpoint", "A=x", *flags]
                self.assertEqual(h.cmd, [*expect, "hcrl_isaaclab:scripts/train.py", "--", "--task", "T"])

    def test_card_scripts_name_a_repo_file_or_a_local_one(self) -> None:
        for script, shipped in (
            ("robot_rl/scripts/census.py", "robot_rl:scripts/census.py"),
            ("robot_rl:scripts/census.py", "robot_rl:scripts/census.py"),
            ("./probe.py", str(Path(self.tmp.name, "probe.py").resolve())),
            ("probe.py", str(Path(self.tmp.name, "probe.py").resolve())),
        ):
            with self.subTest(script=script):
                h = self._pls("--on", "any", "--holder", "me", "--wt", "feat", "--", script)
                self.assertEqual(h.cmd[-4:], ["--wt", "feat", shipped, "--"])

    def test_a_manager_worktree_without_resources_finds_repos_in_the_main_checkout(self) -> None:
        main, wt = Path(self.tmp.name, "main"), Path(self.tmp.name, "main", "worktrees", "w")
        (main / "resources" / "fbexplore_tasks").mkdir(parents=True)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(main)]
        for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"], ["worktree", "add", "-q", str(wt)]):
            subprocess.run([*git, *cmd], check=True, capture_output=True)
        with mock.patch.object(launch, "ROOT", wt):
            h = self._pls("--on", "lease:ab12cd", "--holder", "me", "--", "fbexplore_tasks/scripts/reward_mpc.py")
        self.assertEqual(h.cmd[-2:], ["fbexplore_tasks:scripts/reward_mpc.py", "--"])

    def test_card_scripts_name_a_with_repo_file(self) -> None:
        for with_, script in (
            (["--with", "fbda=/x/fbda"], "fbda/scripts/run.py"),
            (["--with", "fbda=/x/fbda"], "fbda:scripts/run.py"),
            (["--with=fbda=/x/fbda"], "fbda/scripts/run.py"),
        ):
            with self.subTest(with_=with_, script=script):
                h = self._pls("--on", "any", "--holder", "me", *with_, "--", script)
                self.assertEqual(h.cmd[-2:], ["fbda:scripts/run.py", "--"])
        self._refused("--on", "any", "--holder", "me", "--", "fbda/scripts/run.py")

    def test_ray_trains_through_job_and_ships_other_scripts_through_run(self) -> None:
        h = self._pls("--on", "ray", "--", "train", "--task", "T")
        self.assertEqual((h.cmd, h.env), ([launch.RAY_BACKEND, "job", "--task", "T"], {}))
        h = self._pls("--on", "ray", "--wt", "feat", "--", "census", "--n", "2")
        self.assertEqual(h.cmd, [launch.RAY_BACKEND, "run", "hcrl_isaaclab/scripts/census.py", "--n", "2"])
        self.assertEqual(h.env, {"WT": "feat"})
        h = self._pls("--on", "ray", "--", "robot_rl:scripts/census.py")
        self.assertEqual(h.cmd[1:3], ["run", "robot_rl/scripts/census.py"])
        self._refused("--on", "ray", "--", "./probe.py")
        h = self._pls("--on", "ray", "--distributed", "--", "train", "--task", "T")
        self.assertEqual(h.cmd, [launch.RAY_BACKEND, "job_distributed", "--task", "T"])
        self._refused("--on", "ray", "--distributed", "--", "census")
        self._refused("--on", "any", "--holder", "me", "--distributed", "--", "train")
        h = self._pls("--on", "ray", "--wt", "feat", "--wt-data-ok", "a/b", "c/d", "--", "train")
        self.assertEqual(h.env, {"WT": "feat", "WT_DATA_OK": "a/b:c/d"})
        self._refused("--on", "ray", "--wt-data-ok", "a/b", "--", "train")  # no worktree set: nothing to accept
        self._refused("--on", "any", "--holder", "me", "--wt", "feat", "--wt-data-ok", "a/b", "--", "train")

    def test_help_before_the_double_dash_is_ours_after_it_the_scripts(self) -> None:
        self.assertEqual(self._pls("--on", "any", "--help").cmd, [*launch.CARD_CMD, "--help"])
        with mock.patch("sys.stdout"), self.assertRaises(SystemExit) as ctx:
            cli.main(["run", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(self._pls("train", "--help").cmd[-1], "--help")

    def test_pls_ray_is_gone(self) -> None:
        with mock.patch("sys.stdout"), self.assertRaises(SystemExit) as ctx:
            cli.main(["ray", "list"])
        self.assertEqual(ctx.exception.code, 2)


class WorkspaceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(self.tmp)], check=True))
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)

    def test_workspace_packages_install_under_isaaclabs_own_overrides(self) -> None:
        with mock.patch.object(workspace, "ROOT", self.tmp), mock.patch.object(workspace, "VENV", "ilab"):
            self.assertEqual(workspace._isaaclab_overrides(), [], "no Isaac Lab clone: nothing to override")
            Path("resources/IsaacLab").mkdir(parents=True)
            Path("ilab").mkdir()
            Path("resources/IsaacLab/pyproject.toml").write_text(
                '[tool.uv]\noverride-dependencies = ["numpy>=2", "mujoco~=3.12.0"]\n'
            )
            flag, path = workspace._isaaclab_overrides()
        self.assertEqual(flag, "--override")
        self.assertEqual(Path(path).read_text().split(), ["numpy>=2", "mujoco~=3.12.0"])

    def test_isaaclab_mode_reads_the_first_mode_line(self) -> None:
        Path("workspace.yaml").write_text("isaaclab:\n  # mode: none\n  mode: source  # editable\n  mode: pip\n")
        self.assertEqual(workspace._isaaclab_mode(), "source")

    def _setup(self, mode: str, failing: Sequence[str] = ()) -> tuple[list[list[str]], mock.Mock, str]:
        Path("workspace.yaml").write_text(f"isaaclab:\n  mode: {mode}\n")
        Path("resources/robot_rl").mkdir(parents=True)
        Path("resources/robot_rl/pyproject.toml").touch()
        calls = []

        def run(cmd: Sequence[str], **kw: object) -> subprocess.CompletedProcess:
            calls.append(list(cmd))
            failed = any(f in " ".join(cmd) for f in failing)
            return _done(1 if failed else 0, stdout="")

        with (
            mock.patch.object(workspace, "deps"),
            mock.patch.object(workspace, "resolve"),
            mock.patch.object(workspace, "vscode") as vscode,
            mock.patch.object(workspace, "run", side_effect=run),
            mock.patch("sys.stderr") as err,
            mock.patch("sys.stdout"),
        ):
            workspace.setup()
        installs = [c for c in calls if c[:3] == ["uv", "pip", "install"]]
        return installs, vscode, "".join(str(c) for c in err.write.call_args_list)

    def test_mode_none_fetches_repos_and_installs_nothing(self) -> None:
        installs, vscode, _ = self._setup("none")
        self.assertEqual(installs, [])
        vscode.assert_not_called()

    def test_a_failed_install_does_not_stop_the_rest_and_is_reported(self) -> None:
        installs, vscode, err = self._setup("source", failing=("uv sync",))
        self.assertTrue(any("resources/robot_rl" in cmd for cmd in installs))
        self.assertIn("scripts/docker/lock_overrides.txt", installs[-1], "the lock overrides install last")
        vscode.assert_called_once()
        self.assertIn("IsaacLab", err)

    def test_pip_mode_stops_before_installing(self) -> None:
        with self.assertRaises(SystemExit):
            self._setup("pip")

    def test_rc_hook_is_added_once_and_clean_removes_it(self) -> None:
        rc = self.tmp / ".bashrc"
        rc.write_text("export A=1\n")
        with (
            mock.patch.object(workspace, "RC_FILE", rc),
            mock.patch.object(workspace, "run", return_value=_done()),
            mock.patch.object(workspace.shutil, "which", return_value="/usr/bin/x"),
            mock.patch.object(workspace, "WANDB_ENV", self.tmp / "env"),
            mock.patch("sys.stdout"),
        ):
            (self.tmp / "env").touch()
            workspace.deps()
            workspace.deps()
            self.assertEqual(rc.read_text().count(workspace.RC_LINE), 1)
            with mock.patch.object(workspace, "ROOT", self.tmp):
                workspace.clean()
        self.assertEqual(rc.read_text(), "export A=1\n")

    def test_upload_artifacts_needs_the_wandb_env_and_keeps_keys_off_argv(self) -> None:
        with self.assertRaises(SystemExit):
            infra.upload_artifacts(["--list"])
        Path("scripts").mkdir()
        Path("scripts/.env.wandb").write_text("WANDB_API_KEY=secret\n")
        with mock.patch.object(infra, "handoff", _handoff), self.assertRaises(HandoffError) as ctx:
            infra.upload_artifacts(["--list"])
        self.assertEqual(ctx.exception.cmd[0:2], ["bash", "-c"])
        self.assertNotIn("secret", " ".join(ctx.exception.cmd))
        self.assertEqual(ctx.exception.cmd[-1], "--list")


class CloudTest(unittest.TestCase):
    """A cloud CPU-test venv (scripts/cloud/setup.sh) refuses what needs a workspace machine."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(self.tmp)], check=True))

    def _pls(self, *argv: str, cloud: bool = True) -> str:
        marker = self.tmp / ("CLOUD" if cloud else "none")
        if cloud:
            marker.touch()
        with (
            mock.patch.object(cli, "CLOUD_MARKER", marker),
            mock.patch.object(infra, "handoff", _handoff),
            mock.patch.object(workspace, "handoff", _handoff),
            mock.patch.dict(cli.VERBS, run=(*cli.VERBS["run"][:3], mock.Mock(side_effect=HandoffError(["run"], None)))),
            mock.patch("os.chdir"),
            self.assertRaises((SystemExit, HandoffError)) as ctx,
        ):
            cli.main(list(argv))
        return str(ctx.exception)

    def test_compute_verbs_refuse_in_the_cloud_only(self) -> None:
        for argv in (
            ["res", "status"],
            ["stage", "--on", "c"],
            ["new", "x"],
            ["run", "--on", "h", "--", "train"],
            ["run", "--on=h"],
            ["run", "--watch", "j"],
        ):
            with self.subTest(argv=argv):
                self.assertIn("Remote Control", self._pls(*argv))
        self.assertNotIn("Remote Control", self._pls("res", "status", cloud=False))

    def test_tests_and_local_runs_pass_in_the_cloud(self) -> None:
        for argv in (
            ["test", "robot_rl"],
            ["run", "tools/x.py", "--on", "3"],
            ["run", "--wt", "s", "--", "x.py", "--on"],
        ):
            with self.subTest(argv=argv):
                self.assertNotIn("Remote Control", self._pls(*argv))

    def test_pls_test_names_dependency_repos_not_checked_out(self) -> None:
        repo = self.tmp / "resources" / "demo_tasks"
        repo.mkdir(parents=True)
        (self.tmp / "resources" / "hcrl_robots").mkdir()
        (repo / "dependencies.yaml").write_text(
            "deps:\n  - name: hcrl_robots\n  - name: demo_robots\n    ref: main\n  - name: data\n    optional: true\n"
        )
        with mock.patch.object(workspace, "ROOT", self.tmp):
            self.assertEqual(workspace._missing_deps(repo), ["demo_robots"])


class Sim2realTest(unittest.TestCase):
    def _modules(self, fn: Callable) -> dict[str, types.ModuleType]:
        pkg = types.ModuleType("hcrl_sim2real")
        cli_mod = types.ModuleType("hcrl_sim2real.cli")
        cli_mod.__doc__ = "sim2real commands"
        cli_mod.COMMANDS = {"fit": ("hcrl_sim2real.fit_mod", "main")}
        target = types.ModuleType("hcrl_sim2real.fit_mod")
        target.main = fn
        return {"hcrl_sim2real": pkg, "hcrl_sim2real.cli": cli_mod, "hcrl_sim2real.fit_mod": target}

    def test_a_command_runs_from_the_registry_in_the_callers_cwd(self) -> None:
        fn = mock.Mock(side_effect=lambda _: self.assertEqual(sys.argv[0], "pls sim2real fit", "names its usage"))
        with (
            mock.patch.dict(sys.modules, self._modules(fn)),
            mock.patch("os.chdir") as chdir,
            mock.patch.object(sys, "argv", ["pls"]),
        ):
            cli.main(["sim2real", "fit", "runs/a", "--plot"])
        fn.assert_called_once_with(["runs/a", "--plot"])
        chdir.assert_not_called()

    def test_unknown_or_help_prints_the_registry_doc(self) -> None:
        with mock.patch.dict(sys.modules, self._modules(mock.Mock())), mock.patch("sys.stdout"):
            for argv, code in ((["--help"], 0), (["nope"], 1), ([], 1)):
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as ctx:
                    cli.main(["sim2real", *argv])
                self.assertEqual(ctx.exception.code, code)

    def test_missing_package_says_how_to_install_it(self) -> None:
        with mock.patch.dict(sys.modules, {"hcrl_sim2real": None}), self.assertRaises(SystemExit) as ctx:
            cli.main(["sim2real", "fit"])
        self.assertIn("pls setup", str(ctx.exception.code))


class PackagingTest(unittest.TestCase):
    def test_pls_is_the_console_script_of_the_src_package(self) -> None:
        meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(meta["project"]["scripts"], {"pls": "hcrl_cli.cli:main"})
        self.assertEqual(meta["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"], ["src/hcrl_cli"])

    def test_bootstrap_hands_off_to_the_uninstalled_package(self) -> None:
        with tempfile.TemporaryDirectory() as stub:
            uv = Path(stub, "uv")
            uv.write_text('#!/bin/sh\necho "PYTHONPATH=$PYTHONPATH"\necho "$@"\n')
            uv.chmod(0o755)
            env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": stub}
            for args, verb in (([], "setup"), (["res", "pools"], "res pools")):
                out = subprocess.run(
                    ["sh", str(ROOT / "install.sh"), *args], env=env, capture_output=True, text=True, check=True
                ).stdout.splitlines()
                self.assertEqual(out[0], f"PYTHONPATH={ROOT}/src")
                self.assertEqual(out[1], f"run --no-project --python 3.11 python -m hcrl_cli {verb}")


if __name__ == "__main__":
    unittest.main()
