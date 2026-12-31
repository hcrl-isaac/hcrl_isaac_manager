"""Ray launcher: argument quoting and the artifact pre-flight (no Ray, no W&B)."""

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import job_cfg
import preflight
from job_args import split_jobs
from worktree_env import set_worktree, workspace_repos


class SplitJobsTest(unittest.TestCase):
    def test_argument_with_spaces_stays_one_argument(self) -> None:
        tokens = ["ray/wrap_resources.py", "--task", "T1-Kick-v0", "--run_group", "push foot contact"]
        (job,) = split_jobs(tokens)
        self.assertEqual(shlex.split(job), tokens)

    def test_quotes_and_shell_characters_survive(self) -> None:
        tokens = ["train.py", "--run_name", 'a\'b "c" $HOME;rm']
        self.assertEqual(shlex.split(split_jobs(tokens)[0]), tokens)

    def test_standalone_star_separates_jobs(self) -> None:
        jobs = split_jobs(["a.py", "--x", "1", "*", "b.py", "--y", "a*b"])
        self.assertEqual([shlex.split(j) for j in jobs], [["a.py", "--x", "1"], ["b.py", "--y", "a*b"]])

    def test_empty(self) -> None:
        self.assertEqual(split_jobs([]), [])


class WorkspaceReposTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.resources = Path(self.dir.name) / "resources"
        for repo in ("fbexplore_tasks", "hhlm_tasks", "hcrl_robots"):
            (self.resources / repo).mkdir(parents=True)

    def tearDown(self) -> None:
        self.dir.cleanup()

    def test_checkouts_missing_from_gitman_are_not_mounted(self) -> None:
        names = ["hcrl_isaaclab", "robot_rl", "fbexplore_tasks", "hcrl_robots"]
        (self.resources.parent / "gitman.yaml").write_text("".join(f"- name: {n}\n  rev: main\n" for n in names))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(workspace_repos(str(self.resources)), names)
        self.assertIn("hhlm_tasks", err.getvalue())

    def test_without_gitman_every_checkout_counts(self) -> None:
        self.assertIn("hhlm_tasks", workspace_repos(str(self.resources)))

    def test_a_set_takes_a_retired_repos_worktree_from_its_old_checkout(self) -> None:
        names = ["hcrl_isaaclab", "robot_rl", "fbexplore_tasks", "hcrl_robots"]
        (self.resources.parent / "gitman.yaml").write_text("".join(f"- name: {n}\n" for n in names))
        old = self.resources / "hhlm_tasks" / "worktrees" / "feat"
        (old / "hhlm_tasks").mkdir(parents=True)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(set_worktree(str(self.resources), "fbexplore_tasks", "feat"), str(old))
        self.assertIn("pre-rename name is hhlm_tasks", err.getvalue())
        self.assertIn("package is still hhlm_tasks", err.getvalue())
        self.assertEqual(set_worktree(str(self.resources), "fbexplore_tasks", ""), "")
        self.assertEqual(set_worktree(str(self.resources), "hcrl_robots", "feat"), "")
        new = self.resources / "fbexplore_tasks" / "worktrees" / "feat"
        new.mkdir(parents=True)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(set_worktree(str(self.resources), "fbexplore_tasks", "feat"), str(new))

    def test_an_old_checkout_still_in_the_workspace_keeps_its_own_worktree(self) -> None:
        (self.resources / "hhlm_tasks" / "worktrees" / "feat").mkdir(parents=True)
        self.assertEqual(set_worktree(str(self.resources), "fbexplore_tasks", "feat"), "")


class FileMountsTest(unittest.TestCase):
    def test_isaaclab_source_mounts_keep_the_checkout_layout(self) -> None:
        """Isaac Lab finds its root only as <root>/source/isaaclab/isaaclab, so its packages mount under one root."""
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "workspace.yaml").write_text("isaaclab:\n  mode: source\n")
            for pkg in ("isaaclab", "isaaclab_rl"):
                (ws / "resources" / "IsaacLab" / "source" / pkg).mkdir(parents=True)
                (ws / "resources" / "IsaacLab" / "source" / pkg / "setup.py").write_text("")
            (ws / "resources" / "IsaacLab" / "apps").mkdir()
            (ws / "resources" / "robot_rl").mkdir()
            (ws / "resources" / "robot_rl" / "setup.py").write_text("")
            script = Path(__file__).resolve().parents[1] / "build_file_mounts.py"
            out = subprocess.run(
                [sys.executable, str(script)], env={**os.environ, "WORKSPACE_DIR": d}, capture_output=True, text=True
            ).stdout
        self.assertIn('/resources/IsaacLab/source/isaaclab": "/workspace/IsaacLab/source/isaaclab"', out)
        self.assertIn('/resources/IsaacLab/source/isaaclab_rl": "/workspace/IsaacLab/source/isaaclab_rl"', out)
        self.assertIn('/resources/IsaacLab/apps": "/workspace/IsaacLab/apps"', out)
        self.assertIn('/resources/robot_rl": "/workspace/ext/robot_rl"', out)
        self.assertNotIn("/workspace/ext/isaaclab", out)

    def test_a_set_worktree_the_job_does_not_ship_is_named(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as d:
            for repo in ("robot_rl", "hcrl_retargeting", "hcrl_robots"):
                Path(d, "resources", repo, "worktrees", "feat").mkdir(parents=True)
            Path(d, "resources", "robot_rl", "worktrees", "feat", "setup.py").write_text("")
            script = Path(__file__).resolve().parents[1] / "build_file_mounts.py"
            env = {**os.environ, "WORKSPACE_DIR": d, "WT": "feat"}
            run = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        self.assertIn('robot_rl/worktrees/feat": "/workspace/ext/robot_rl"', run.stdout)
        for repo in ("hcrl_retargeting", "hcrl_robots"):  # hcrl_robots is no Python package, so it is not mounted
            self.assertNotIn(repo, run.stdout)
            self.assertIn(f"{repo} is not in this run's worktree set", run.stderr)


class SubmitConfigTest(unittest.TestCase):
    def test_each_submit_reads_its_own_rendered_config(self) -> None:
        """A shared rendered config can be re-rendered by a concurrent submit (another WT) before it is read."""
        import re

        sh = (Path(__file__).resolve().parents[1] / "ray_interface.sh").read_text()
        self.assertIn('CONFIG_DIR="$(mktemp -d', sh)
        reads = re.findall(r"job_config=([^\s]+)|--job_config (\S+)", sh)
        paths = [a or b for a, b in reads if (a or b) != "$job_config"]
        self.assertTrue(paths)
        for path in paths:
            self.assertIn("CONFIG_DIR", path, f"{path} reads the shared rendered config")


class BusyTest(unittest.TestCase):
    JOBS = [
        {"submission_id": "raysubmit_a", "status": "RUNNING", "start_time": 1_700_000_000_000,
         "metadata": {"user_id": "me", "wt": "bl-fz-kick"}, "entrypoint": "x --task fbexplore/T1-Kick-v0 --seed 1"},
        {"submission_id": "raysubmit_b", "status": "SUCCEEDED", "metadata": {"user_id": "me"}},
        {"submission_id": "raysubmit_c", "status": "PENDING", "metadata": {"user_id": "someone"}},
    ]  # fmt: skip

    def _main(self, env: dict) -> tuple[int, str]:
        import busy

        resp = mock.MagicMock()
        resp.__enter__.return_value = io.StringIO(json.dumps(self.JOBS))
        err = io.StringIO()
        with (
            mock.patch.object(busy.urllib.request, "urlopen", return_value=resp),
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(sys, "argv", ["busy.py", "http://ray:8265", "me"]),
            contextlib.redirect_stderr(err),
        ):
            try:
                busy.main()
            except SystemExit as exc:
                return int(exc.code or 0), err.getvalue()
        return 0, err.getvalue()

    def test_a_running_job_of_this_user_refuses_the_submit_naming_it(self) -> None:
        os.environ.pop("RAY_ALONGSIDE", None)
        rc, err = self._main({})
        self.assertEqual(rc, 1)
        self.assertIn("raysubmit_a RUNNING", err)
        self.assertIn("--wt bl-fz-kick, task fbexplore/T1-Kick-v0", err)
        self.assertNotIn("raysubmit_b", err, "a finished job is no obstacle")
        self.assertNotIn("raysubmit_c", err, "another user's job is not this check's business")

    def test_alongside_submits_anyway(self) -> None:
        self.assertEqual(self._main({"RAY_ALONGSIDE": "1"})[0], 0)

    def test_an_unreadable_cluster_warns_and_lets_the_submit_through(self) -> None:
        import busy

        err = io.StringIO()
        with (
            mock.patch.object(busy.urllib.request, "urlopen", side_effect=OSError("refused")),
            mock.patch.object(sys, "argv", ["busy.py", "http://ray:8265", "me"]),
            contextlib.redirect_stderr(err),
        ):
            busy.main()
        self.assertIn("not checking", err.getvalue())


class TemplateExcludesTest(unittest.TestCase):
    def test_every_job_template_excludes_what_preflight_checks(self) -> None:
        tools = Path(__file__).resolve().parents[1] / "tools"
        templates = sorted(tools.glob("*job_config*.template.yaml"))
        self.assertGreaterEqual(len(templates), 3)
        for path in templates:
            excludes = {line.strip()[3:-1] for line in path.read_text().splitlines() if line.startswith('  - "')}
            with self.subTest(template=path.name):
                self.assertTrue(set(preflight.ARTIFACT_EXCLUDES) <= excludes, sorted(excludes))
                self.assertTrue(set(preflight.UPLOAD_EXCLUDES) <= excludes, sorted(excludes))
                self.assertFalse(any(e.startswith("**/.git/") for e in excludes), "a partial .git still ships")
                self.assertFalse(any("bfmzero" in e for e in excludes))


class PreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name) / "fbexplore_tasks"
        for d in (
            "fbexplore_tasks/policies/fbcpr/t1/bfmzero_a",
            "fbexplore_tasks/policies/fbcpr/t1/bfmzero_a/nested",
            "fbexplore_tasks/policies/cvae/t1/cvae_bfm_x",
            "fbexplore_tasks/agile/crab/style_data",
            "worktrees/wt/fbexplore_tasks/policies/fbcpr/t1/bfmzero_wt",
            "scripts/bfmzero_not_a_policy",
        ):
            (root / d).mkdir(parents=True)
        (root / "fbexplore_tasks/policies/fbcpr/g1").mkdir(parents=True)
        (root / "fbexplore_tasks/policies/fbcpr/g1/buffer.hdf5").write_bytes(b"x")
        (root / "fbexplore_tasks/mcp/policies").mkdir(parents=True)
        (root / "fbexplore_tasks/mcp/policies/approach.pt").write_bytes(b"x")  # shallow: ships with the code
        self.root = root
        self.all = [
            "fbexplore_tasks/fbexplore_tasks/agile/crab/style_data",
            "fbexplore_tasks/fbexplore_tasks/policies/cvae/t1/cvae_bfm_x",
            "fbexplore_tasks/fbexplore_tasks/policies/fbcpr/g1/buffer.hdf5",
            "fbexplore_tasks/fbexplore_tasks/policies/fbcpr/t1/bfmzero_a",
        ]
        self.saved = preflight.mounted_sources, preflight._published_rel_paths

    def tearDown(self) -> None:
        preflight.mounted_sources, preflight._published_rel_paths = self.saved
        self.dir.cleanup()

    def test_finds_every_exported_policy_and_style_data(self) -> None:
        self.assertEqual(preflight.artifact_only_dirs(str(self.root), "fbexplore_tasks"), self.all)

    def run_main(self, published: set[str], *command: str) -> int:
        preflight.mounted_sources = lambda wt: [(str(self.root), "fbexplore_tasks")]
        preflight._published_rel_paths = lambda: published
        try:
            preflight.main(*command)
        except SystemExit as exc:
            return exc.code
        return 0

    def test_passes_when_all_published(self) -> None:
        self.assertEqual(self.run_main(set(self.all)), 0)

    def test_fails_naming_the_missing_dir(self) -> None:
        self.assertEqual(self.run_main(set(self.all[:-1])), 1)

    def test_only_entries_the_cfgs_reference_count(self) -> None:
        missing = "fbexplore_tasks/fbexplore_tasks/policies/fbcpr/t1/bfmzero_a"
        published = set(self.all) - {missing}
        for used, code in (("bfmzero_a/policy.pt", 1), ("bfmzero_a", 1), ("bfmzero_ab/policy.pt", 0), ("other", 0)):
            blob = json.dumps({"policy": f"/elsewhere/wt/fbexplore_tasks/policies/fbcpr/t1/{used}"})
            with self.subTest(used=used), mock.patch.object(preflight, "job_cfgs", lambda args, wt, b=blob: b):
                self.assertEqual(self.run_main(published, "job", "--task", "T1-Kick-v0"), code)

    def test_every_entry_counts_when_the_cfgs_are_unknown(self) -> None:
        published = set(self.all[:-1])
        self.assertEqual(self.run_main(published, "job", "--num_envs", "8"), 1)  # no --task
        failed = mock.Mock(returncode=1, stderr="KeyError: no such task")
        with mock.patch.object(preflight.subprocess, "run", return_value=failed):
            self.assertEqual(self.run_main(published, "job", "--task", "Unknown-v0"), 1)

    def test_a_script_is_checked_against_every_entry(self) -> None:
        published = set(self.all[:-1])
        with mock.patch.object(preflight.subprocess, "run", side_effect=AssertionError("cfgs built")):
            self.assertEqual(self.run_main(published, "run", "a_tasks/scripts/x.py", "--task", "T1-Kick-v0"), 1)

    def test_every_job_of_a_submit_is_read(self) -> None:
        def build(cmd: list[str], **_: object) -> mock.Mock:
            Path(cmd[2]).write_text(" ".join(cmd[3:]))
            return mock.Mock(returncode=0, stderr="")

        with mock.patch.object(preflight.subprocess, "run", side_effect=build):
            blob = preflight.job_cfgs(("--task", "A-v0", "*", "--task", "B-v0", "env.x=1"), "")
        self.assertEqual(blob, "--task A-v0\n--task B-v0 env.x=1")

    def test_unreadable_wandb_warns_and_passes(self) -> None:
        preflight.mounted_sources = lambda wt: [(str(self.root), "fbexplore_tasks")]

        def boom() -> set[str]:
            raise RuntimeError("no network")

        preflight._published_rel_paths = boom
        preflight.main()


class SyncTest(unittest.TestCase):
    """What a submit uploads: only published artifacts that the job uses and whose data changed here."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.published: list[str] = []
        self.manifests: dict[str, dict] = {}
        self.specs = [self._artifact("a_tasks/a_tasks/policies/x/t1/used"), self._artifact("motion_datasets")]
        module = types.SimpleNamespace(
            discover=lambda: self.specs,
            _present=os.path.exists,
            _project=lambda: "me/hcrl_resources",
            _upload_files=lambda src: [(str(f), str(f.relative_to(src))) for f in Path(src).rglob("*") if f.is_file()],
            publish=lambda dest, *, name, tier, extra_paths: self.published.append(name),
        )
        api = types.SimpleNamespace(artifact=self._remote)
        self.blob = '{"path": "/r/a_tasks/worktrees/wt/a_tasks/policies/x/t1/used/policy.pt"}'
        (self.root / "scripts").mkdir()
        (self.root / "scripts" / ".env.wandb").touch()
        for patch in (
            mock.patch.object(preflight, "WORKSPACE_DIR", str(self.root)),
            mock.patch.object(preflight, "_artifacts_module", lambda: module),
            mock.patch.dict(sys.modules, {"wandb": types.SimpleNamespace(Api=lambda: api)}),
            mock.patch.object(preflight, "job_cfgs", lambda args, wt: self.blob if args else None),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _artifact(self, rel: str) -> types.SimpleNamespace:
        dest = self.root / rel
        dest.mkdir(parents=True)
        (dest / "policy.pt").write_bytes(b"weights")
        (dest / "README.md").write_text("docs")
        self.manifests[rel] = {
            f.name: types.SimpleNamespace(size=f.stat().st_size, digest=preflight._digest(str(f)))
            for f in dest.iterdir()
        }
        return types.SimpleNamespace(key=rel, rel_path=rel, dest=str(dest), version="v3", tier="cache",
                                     extra_rel_paths=(), extra_dests=())  # fmt: skip

    def _remote(self, ref: str) -> types.SimpleNamespace:
        key = ref.removeprefix("me/hcrl_resources/").removesuffix(":v3")
        return types.SimpleNamespace(manifest=types.SimpleNamespace(entries=self.manifests[key]))

    def sync(self, *command: str) -> list[str]:
        preflight.sync_artifacts(*command)
        return self.published

    def test_unchanged_artifacts_upload_nothing_and_build_no_cfgs(self) -> None:
        with mock.patch.object(preflight, "job_cfgs", side_effect=AssertionError("cfgs built")):
            self.assertEqual(self.sync("job", "--task", "A-v0"), [])

    def test_a_docs_only_change_uploads_nothing(self) -> None:
        for spec in self.specs:
            Path(spec.dest, "README.md").write_text("other docs")
            Path(spec.dest, "NOTES.md").write_text("new docs")
        self.assertEqual(self.sync("job", "--task", "A-v0"), [])

    def test_only_the_changed_artifact_the_job_uses_uploads(self) -> None:
        for spec in self.specs:
            Path(spec.dest, "policy.pt").write_bytes(b"WEIGHTS")  # same size
        self.assertEqual(self.sync("job", "--task", "A-v0"), [self.specs[0].key])

    def test_a_changed_artifact_named_by_resources_uploads(self) -> None:
        Path(self.specs[1].dest, "policy.pt").write_bytes(b"other")
        for flag in (["--resources", "x,motion_datasets"], ["--resources=motion_datasets"]):
            with self.subTest(flag=flag):
                self.published.clear()
                self.assertEqual(self.sync("job", "--task", "B-v0", "*", "--task", "A-v0", *flag), ["motion_datasets"])

    def test_nothing_uploads_without_the_wandb_env_file(self) -> None:
        Path(self.specs[0].dest, "policy.pt").write_bytes(b"other")
        (self.root / "scripts" / ".env.wandb").unlink()
        self.assertEqual(self.sync("job", "--task", "A-v0"), [])

    def test_a_script_uploads_every_changed_artifact(self) -> None:
        Path(self.specs[1].dest, "new.pt").write_bytes(b"x")
        self.assertEqual(self.sync("run", "a_tasks/scripts/x.py", "--resources"), ["motion_datasets"])  # its own flag

    def test_failures_do_not_stop_the_submit(self) -> None:
        self.manifests.clear()  # neither artifact's published version can be read
        self.assertEqual(self.sync("job", "--task", "A-v0"), [])
        with mock.patch.object(preflight, "_artifacts_module", side_effect=OSError("offline")):
            self.assertEqual(self.sync("job", "--task", "A-v0"), [])


class JobArgsTest(unittest.TestCase):
    def test_overrides_are_told_from_flag_values(self) -> None:
        tokens = ["--task=T1-Kick-v0", "--run_name", "env.x=1", "--max_iterations", "5", "--headless", "env.y=[1,2]",
                  "physics=physx", "agent.lr=1"]  # fmt: skip
        args, overrides = job_cfg.parse_job(tokens)
        self.assertEqual(args.task, "T1-Kick-v0")
        self.assertEqual(overrides, ["env.y=[1,2]", "physics=physx", "agent.lr=1"])


class WorktreeDataTest(unittest.TestCase):
    """A --wt job whose artifact-only data differs from W&B's would train on W&B's copy: refused before submit."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.wt = Path(self.dir.name) / "ssti_tasks" / "worktrees" / "momonly"
        data = self.wt / "ssti_tasks" / "agile" / "style_data"
        data.mkdir(parents=True)
        (data / "traverse.pt").write_bytes(b"140 columns")
        self.rel = "ssti_tasks/ssti_tasks/agile/style_data"
        self.saved = (preflight.mounted_sources, preflight._published_rel_paths, preflight._published_digests)
        preflight.mounted_sources = lambda wt: [(str(self.wt), "ssti_tasks")]
        preflight._published_rel_paths = lambda: {self.rel}

    def tearDown(self) -> None:
        preflight.mounted_sources, preflight._published_rel_paths, preflight._published_digests = self.saved
        self.dir.cleanup()

    def run_main(self, published_bytes: bytes, accepted: str = "") -> tuple[int, str]:
        digest = preflight.local_digests(self._file(published_bytes))
        preflight._published_digests = lambda rels: {r: ("traverse:v3", digest) for r in rels}
        err = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"WT": "momonly", "WT_DATA_OK": accepted}),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                preflight.main()
            except SystemExit as exc:
                return exc.code, err.getvalue()
        return 0, err.getvalue()

    def _file(self, content: bytes) -> str:
        path = Path(self.dir.name) / "published.pt"
        path.write_bytes(content)
        return str(path)

    def test_differing_worktree_data_is_refused_naming_it(self) -> None:
        code, err = self.run_main(b"134 columns")
        self.assertEqual(code, 1)
        self.assertIn(self.rel, err)
        self.assertIn("traverse:v3", err)

    def test_matching_worktree_data_passes(self) -> None:
        self.assertEqual(self.run_main(b"140 columns")[0], 0)

    def test_differing_data_the_job_does_not_use_passes(self) -> None:
        with mock.patch.object(preflight, "job_cfgs", lambda args, wt: "{}"):
            self.assertEqual(self.run_main(b"134 columns")[0], 0)

    def test_lfs_pointers_are_refused_with_the_pull(self) -> None:
        pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:ab\nsize 9\n"
        (self.wt / "ssti_tasks" / "agile" / "style_data" / "traverse.pt").write_bytes(pointer)
        code, err = self.run_main(b"134 columns")
        self.assertEqual(code, 1)
        self.assertIn("git lfs pull", err)

    def test_a_differing_readme_alone_is_not_a_difference(self) -> None:
        data = self.wt / "ssti_tasks" / "agile" / "style_data"
        (data / "README.md").write_text("an older description")  # docs never reach the comparison
        self.assertEqual(self.run_main(b"140 columns")[0], 0)

    def test_the_refusal_names_the_opt_out(self) -> None:
        self.assertIn(f"--wt-data-ok {self.rel}", self.run_main(b"134 columns")[1])

    def test_an_accepted_entry_warns_and_passes(self) -> None:
        code, err = self.run_main(b"134 columns", accepted=self.rel)
        self.assertEqual(code, 0)
        self.assertIn("--wt-data-ok accepts it", err)

    def test_mounts_are_printed(self) -> None:
        out = io.StringIO()
        preflight._published_digests = lambda rels: {}
        with mock.patch.dict(os.environ, {"WT": "momonly"}), contextlib.redirect_stdout(out):
            preflight.main()
        self.assertIn("WT=momonly mounts ssti_tasks from worktrees/momonly", out.getvalue())


if __name__ == "__main__":
    unittest.main()


class ExtScriptTest(unittest.TestCase):
    def test_a_repo_script_maps_to_its_worker_mount(self) -> None:
        from job_args import ext_script

        self.assertEqual(
            ext_script("hcrl_isaaclab/scripts/video_logger.py"), "/workspace/ext/hcrl_isaaclab/scripts/video_logger.py"
        )

    def test_paths_outside_a_shipped_repo_are_refused(self) -> None:
        from job_args import ext_script

        for bad in ("/abs/x.py", "hcrl_isaaclab/../x.py", "video_logger.py", "hcrl_isaaclab/scripts/run.sh", "a//b.py"):
            with self.assertRaises(ValueError, msg=bad):
                ext_script(bad)


class SubmitPreparationTest(unittest.TestCase):
    def test_every_submitting_subcommand_renders_and_syncs_first(self) -> None:
        """A subcommand that submits without re-rendering ships whatever job config another session left behind."""
        import re

        text = (Path(__file__).resolve().parents[1] / "ray_interface.sh").read_text()
        prepare = re.search(r"^\s+([\w|]+)\)\n\s+prepare_submit", text, re.M)
        self.assertIsNotNone(prepare)
        prepared = set(prepare.group(1).split("|"))
        submitting = set()
        for m in re.finditer(r"^    ([\w|]+)\)\n(.*?)^        ;;", text, re.M | re.S):
            if "submit_job.py" in m.group(2):
                submitting.update(m.group(1).split("|"))
        self.assertTrue(submitting)
        self.assertEqual(submitting - prepared, set())
