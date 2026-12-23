"""resolve_workspace.py: optional deps a user can't read are skipped, own-repo projects resolve from their own URL."""

import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import yaml  # ruff: ignore[unused-import]
except ImportError:  # the CI test env is stdlib-only; nothing under test reads or writes YAML
    sys.modules["yaml"] = types.ModuleType("yaml")
import resolve_workspace as rw

DEPS = {
    "fbexplore_tasks": [
        {"name": "hcrl_isaaclab", "ref": "main"},
        {"name": "motion_datasets", "git": "https://example.org/data", "optional": True, "note": "a copy is on box"},
    ]
}


class OptionalDepsTest(unittest.TestCase):
    def _resolve(self) -> dict:
        manifest = {"always": ["hcrl_isaaclab"], "projects": ["fbexplore"], "refs": {}}
        with mock.patch.object(rw, "_read_deps", lambda d: DEPS.get(d.name, [])):
            return rw.resolve(manifest)

    def test_resolve_carries_optional_and_note(self) -> None:
        resolved = self._resolve()
        self.assertTrue(resolved["motion_datasets"]["optional"])
        self.assertEqual(resolved["motion_datasets"]["note"], "a copy is on box")
        self.assertFalse(resolved["hcrl_isaaclab"]["optional"])

    def test_an_unreachable_optional_dep_is_dropped_with_one_warning(self) -> None:
        resolved, warned, out = self._resolve(), set(), io.StringIO()
        with mock.patch.object(rw, "reachable", return_value=False) as probe, contextlib.redirect_stdout(out):
            kept = rw.drop_unreachable(resolved, warned)
            again = rw.drop_unreachable(resolved, warned)
        self.assertNotIn("motion_datasets", kept)
        self.assertEqual(set(kept), {"hcrl_isaaclab", "fbexplore_tasks"}, "required repos are never dropped")
        self.assertEqual(kept, again)
        self.assertEqual(probe.call_count, 1, "only optional deps are probed, once")
        self.assertEqual(
            out.getvalue().count("WARNING motion_datasets: no access to https://example.org/data"), 1, out.getvalue()
        )
        self.assertIn("tasks that load it stop at load; a copy is on box", out.getvalue())

    def test_the_map_says_what_each_repo_is_and_who_needs_it(self) -> None:
        defaults = {
            "repos": {"hcrl_isaaclab": {"description": "core", "kind": "library"}},
            "available_projects": [{"name": "fbexplore", "description": "FB-Explore tasks"}],
        }
        manifest = {"always": ["hcrl_isaaclab"], "projects": ["fbexplore"], "refs": {}}
        with (
            mock.patch.object(rw, "_read_deps", lambda d: DEPS.get(d.name, [])),
            tempfile.TemporaryDirectory() as tmp,
        ):
            repos = rw.workspace_map(manifest, defaults, Path(tmp))["repos"]
        self.assertEqual(repos["hcrl_isaaclab"]["required_by"], ["always", "fbexplore_tasks"])
        self.assertEqual(repos["hcrl_isaaclab"]["kind"], "library")
        self.assertEqual(repos["fbexplore_tasks"]["description"], "FB-Explore tasks")
        self.assertEqual(repos["fbexplore_tasks"]["kind"], "tasks")
        self.assertEqual(repos["motion_datasets"]["required_by"], ["fbexplore_tasks"])
        self.assertFalse(repos["motion_datasets"]["checked_out"])

    def test_a_reachable_optional_dep_is_kept(self) -> None:
        with mock.patch.object(rw, "reachable", return_value=True):
            self.assertIn("motion_datasets", rw.drop_unreachable(self._resolve(), set()))

    def _hf(self) -> dict:
        resolved = self._resolve()
        resolved["motion_datasets"]["git"] = "https://huggingface.co/datasets/o/motion_datasets"
        return resolved

    def test_a_hf_repo_without_a_login_prints_the_login_command_when_not_interactive(self) -> None:
        out = io.StringIO()
        with (
            mock.patch.object(rw, "reachable", return_value=False),
            mock.patch.object(rw, "_git_credential", return_value=False),
            mock.patch.object(rw, "hf_login_hint", return_value="hf auth login --add-to-git-credential"),
            contextlib.redirect_stdout(out),
        ):
            kept = rw.drop_unreachable(self._hf(), set(), interactive=False)
        self.assertNotIn("motion_datasets", kept)
        self.assertIn("needs a Hugging Face login. Run `hf auth login --add-to-git-credential`", out.getvalue())

    def test_a_hf_login_without_access_says_so(self) -> None:
        out = io.StringIO()
        with (
            mock.patch.object(rw, "reachable", return_value=False),
            mock.patch.object(rw, "_git_credential", return_value=True),
            contextlib.redirect_stdout(out),
        ):
            kept = rw.drop_unreachable(self._hf(), set(), interactive=True)
        self.assertNotIn("motion_datasets", kept)
        self.assertIn(
            "no access to https://huggingface.co/datasets/o/motion_datasets (or its stored token is no longer valid",
            out.getvalue(),
        )

    def test_an_interactive_hf_login_retries_the_fetch(self) -> None:
        runs = []
        probes = iter([False, True, True])
        with (
            mock.patch.object(rw, "reachable", side_effect=lambda *a: next(probes)),
            mock.patch.object(rw, "_git_credential", return_value=False),
            mock.patch.object(rw, "hf_login_hint", return_value="hf auth login --add-to-git-credential"),
            mock.patch.object(rw, "_hf_cli", return_value=["hf"]),
            mock.patch.object(
                rw.subprocess,
                "run",
                side_effect=lambda cmd, **k: runs.append(cmd) or types.SimpleNamespace(returncode=0),
            ),
            mock.patch("builtins.input", return_value=""),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            warned: set[str] = set()
            kept = rw.drop_unreachable(self._hf(), warned, interactive=True)
            again = rw.drop_unreachable(self._hf(), warned, interactive=True)
        self.assertIn("motion_datasets", kept, "readable after the login")
        self.assertIn("motion_datasets", again, "the resolve loop's next pass keeps it too")
        self.assertEqual(runs, [["hf", "auth", "login", "--add-to-git-credential"]], "one login")

    def test_a_readable_hf_repo_without_a_login_offers_one_once_for_pushing(self) -> None:
        runs = []
        with (
            mock.patch.object(rw, "_git_credential", return_value=False),
            mock.patch.object(rw, "hf_login_hint", return_value="hf auth login --add-to-git-credential"),
            mock.patch.object(rw, "_hf_cli", return_value=["hf"]),
            mock.patch.object(
                rw.subprocess,
                "run",
                side_effect=lambda cmd, **k: runs.append(cmd) or types.SimpleNamespace(returncode=0),
            ),
            mock.patch("builtins.input", return_value=""),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            asked: set[str] = set()
            rw.hf_login_for_push(self._hf(), asked, interactive=True)
            rw.hf_login_for_push(self._hf(), asked, interactive=True)
        self.assertEqual(runs, [["hf", "auth", "login", "--add-to-git-credential"]], "one login, on the first pass")

    def test_a_hf_login_already_stored_is_not_asked_for(self) -> None:
        out = io.StringIO()
        with (
            mock.patch.object(rw, "_git_credential", return_value=True),
            mock.patch("builtins.input", side_effect=AssertionError("prompted")),
            contextlib.redirect_stdout(out),
        ):
            rw.hf_login_for_push(self._hf(), set(), interactive=True)
        self.assertEqual(out.getvalue(), "")

    def test_the_probe_never_prompts(self) -> None:
        seen = {}

        def run(cmd: list[str], env: dict[str, str], **_kw: object) -> types.SimpleNamespace:
            seen["cmd"], seen["env"] = cmd, env
            return types.SimpleNamespace(returncode=128)

        with mock.patch.object(rw.subprocess, "run", run):
            self.assertFalse(rw.reachable("https://example.org/data", "main"))
        self.assertEqual(seen["cmd"][:3], ["git", "ls-remote", "--exit-code"])
        self.assertEqual(seen["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertIn("BatchMode=yes", seen["env"]["GIT_SSH_COMMAND"])

    def test_a_host_that_never_answers_is_unreachable(self) -> None:
        def run(cmd: list[str], timeout: float, **_kw: object) -> None:
            self.assertEqual(timeout, rw.PROBE_TIMEOUT_S)
            raise rw.subprocess.TimeoutExpired(cmd, timeout)

        with mock.patch.object(rw.subprocess, "run", run):
            self.assertFalse(rw.reachable("https://example.org/data", "main"))


CATALOG = {"org": "hcrl-isaac", "always": ["hcrl_isaaclab", "robot_rl"], "available_projects": [{"name": "fbexplore"}]}
OWN = {"name": "foo", "git": "https://github.com/someone/foo_tasks.git", "ref": "dev"}
OWN_DEPS = {"foo_tasks": [{"name": "hcrl_isaaclab", "ref": "main"}, {"name": "hcrl_robots", "ref": "main"}]}


class DivergedTest(unittest.TestCase):
    """A rewritten upstream is named, not passed over: gitman's fast-forward-only pull skips it silently."""

    def setUp(self) -> None:
        import subprocess
        import tempfile

        self.root = Path(tempfile.mkdtemp())
        env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin", "HOME": str(self.root)}  # fmt: skip
        self.git = lambda repo, *a: subprocess.run(
            ["git", "-C", str(repo), *a], check=True, capture_output=True, env=env
        )
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        self.git(self.upstream, "init", "-q", "-b", "main")
        (self.upstream / "f").write_text("old")
        self.git(self.upstream, "add", "f")
        self.git(self.upstream, "commit", "-qm", "old")
        self.git(self.root, "clone", "-q", str(self.upstream), str(self.root / "resources" / "data"))
        self.clone = self.root / "resources" / "data"

    def test_a_squashed_upstream_is_reported(self) -> None:
        (self.upstream / "f").write_text("new")
        self.git(self.upstream, "commit", "-qa", "--amend", "-m", "squashed")
        self.git(self.clone, "fetch", "-q", "--force", "origin")
        self.assertEqual(rw.diverged({"data": {"ref": "main"}}, self.root / "resources"), [("data", "main")])

    def test_a_clone_behind_or_on_another_branch_is_not(self) -> None:
        (self.upstream / "f").write_text("next")
        self.git(self.upstream, "commit", "-qam", "next")
        self.git(self.clone, "fetch", "-q", "origin")
        self.assertEqual(rw.diverged({"data": {"ref": "main"}}, self.root / "resources"), [], "fast-forwardable")
        self.git(self.clone, "checkout", "-q", "-b", "mine")
        self.git(self.clone, "commit", "-q", "--allow-empty", "-m", "mine")
        self.assertEqual(rw.diverged({"data": {"ref": "main"}}, self.root / "resources"), [], "not on its ref")


class OwnProjectTest(unittest.TestCase):
    def _manifest(self, user: dict) -> dict:
        """``load_manifest`` over ``CATALOG`` and the per-user selection ``user`` (YAML parsing stubbed)."""
        with tempfile.TemporaryDirectory() as tmp:
            defaults, selection = Path(tmp, "defaults.yaml"), Path(tmp, "workspace.yaml")
            defaults.write_text("defaults")
            selection.write_text("user")
            parsed = {"defaults": CATALOG, "user": user}
            with (
                mock.patch.object(rw, "DEFAULTS", defaults),
                mock.patch.object(rw.yaml, "safe_load", lambda text: parsed[text], create=True),
            ):
                return rw.load_manifest(selection)

    def test_an_own_project_skips_the_catalog_check_and_resolves_from_its_url(self) -> None:
        manifest = self._manifest({"projects": ["fbexplore", OWN]})
        self.assertEqual(manifest["projects"], ["fbexplore", "foo"])
        with mock.patch.object(rw, "_read_deps", lambda d: OWN_DEPS.get(d.name, [])):
            resolved = rw.resolve(manifest)
        self.assertEqual(resolved["foo_tasks"]["git"], OWN["git"])
        self.assertEqual(resolved["foo_tasks"]["ref"], "dev")
        self.assertEqual(resolved["fbexplore_tasks"]["git"], "git@github.com:hcrl-isaac/fbexplore_tasks.git")
        self.assertEqual(
            resolved["hcrl_robots"]["git"], "git@github.com:hcrl-isaac/hcrl_robots.git", "its deps resolve"
        )

    def test_a_refs_pin_still_wins_over_an_own_projects_ref(self) -> None:
        manifest = self._manifest({"projects": [OWN], "refs": {"foo_tasks": "feat/x"}})
        with mock.patch.object(rw, "_read_deps", lambda d: []):
            self.assertEqual(rw.resolve(manifest)["foo_tasks"]["ref"], "feat/x")

    def test_a_catalog_name_without_a_url_is_still_checked(self) -> None:
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stdout(io.StringIO()):
            self._manifest({"projects": [{"name": "nope"}]})
        self.assertIn("unknown project 'nope'", str(ctx.exception))

    def test_the_committed_core_leaves_hcrl_sim2real_to_the_projects_that_need_it(self) -> None:
        defaults = (Path(__file__).resolve().parents[3] / "workspace.defaults.yaml").read_text()
        always = next(line for line in defaults.splitlines() if line.startswith("always:"))
        repos = [r.strip() for r in always.split("#")[0].split("[", 1)[1].split("]")[0].split(",")]
        self.assertEqual(repos, ["hcrl_isaaclab", "robot_rl", "hcrl_robots"])
        with mock.patch.object(rw, "_read_deps", lambda d: []):
            self.assertNotIn("hcrl_sim2real", rw.resolve({"always": repos, "projects": [], "refs": {}}))


if __name__ == "__main__":
    unittest.main()
