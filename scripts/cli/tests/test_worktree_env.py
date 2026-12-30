"""worktree_env.py: which repos a worktree set imports from its worktrees, and what it says about the rest."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import worktree_env


class SelectTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.resources = Path(tmp.name) / "resources"
        for repo in ("hcrl_isaaclab", "robot_rl", "hcrl_retargeting", "hcrl_vlm", "hcrl_sim2real"):
            (self.resources / repo).mkdir(parents=True)
        for patch in (
            mock.patch.object(worktree_env, "RESOURCES_DIR", str(self.resources)),
            mock.patch.object(worktree_env, "_noted", set()),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _worktree(self, repo: str, *inside: str) -> str:
        path = self.resources / repo / "worktrees" / "feat"
        path.joinpath(*inside).mkdir(parents=True)
        return str(path)

    def _select(self, name: str = "feat") -> tuple[list[str], list[str], str]:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            path, _, overridden = worktree_env.select(name)
        return path.split(":"), overridden, err.getvalue()

    def test_a_library_repos_worktree_is_imported(self) -> None:
        rl, vlm, real = (self._worktree(r) for r in ("robot_rl", "hcrl_vlm", "hcrl_sim2real"))
        retargeting = self._worktree("hcrl_retargeting", "holosoma_retargeting")
        path, _, err = self._select()
        self.assertCountEqual(path, [rl, vlm, real, f"{retargeting}/holosoma_retargeting"])
        self.assertEqual(err, "")

    def test_a_library_repos_worktree_alone_is_a_set(self) -> None:
        self._worktree("hcrl_retargeting", "holosoma_retargeting")
        self.assertEqual(self._select()[1], ["hcrl_retargeting"])

    def test_hcrl_retargeting_precedes_holosoma(self) -> None:
        """Both provide holosoma_retargeting, and hcrl_retargeting replaces holosoma."""
        self._worktree("holosoma")
        self._worktree("hcrl_retargeting")
        self.assertEqual(self._select()[1], ["hcrl_retargeting", "holosoma"])

    def test_a_worktree_the_run_does_not_use_is_named_once(self) -> None:
        self._worktree("robot_rl")
        self._worktree("motion_datasets")
        unused = self._worktree("IsaacLab")
        built = self._worktree("hcrl_retargeting", "cafe_mpc")
        err = self._select()[2]
        self.assertIn(f"IsaacLab is not in this run's worktree set: {unused} is NOT used", err)
        self.assertIn(f"NOT {built}/cafe_mpc", err)
        self.assertEqual(len(err.splitlines()), 2, "motion_datasets is read through the resources view")
        self.assertEqual(self._select()[2], "")

    def test_a_run_building_the_compiled_package_uses_the_worktrees(self) -> None:
        wt = self._worktree("hcrl_retargeting", "cafe_mpc")
        with mock.patch("sys.stderr", io.StringIO()) as err:
            worktree_env.note_unused(str(self.resources), "feat", {"hcrl_retargeting": str(wt)}, builds=True)
        self.assertEqual(err.getvalue(), "")

    def test_a_sets_runs_find_the_deploy_repo_through_its_variable(self) -> None:
        """An hcrl_sim2real worktree has no booster-deploy beside it."""
        self._worktree("robot_rl")
        with mock.patch.dict("os.environ"):
            worktree_env.os.environ.pop("BOOSTER_DEPLOY_ROOT", None)
            self.assertEqual(worktree_env.deploy_env("feat"), {}, "the workspace has none")
            main = self.resources / "booster-deploy"
            main.mkdir()
            self.assertEqual(worktree_env.deploy_env("feat"), {"BOOSTER_DEPLOY_ROOT": str(main)})
            self.assertEqual(worktree_env.deploy_env(""), {})
            wt = self._worktree("booster-deploy")
            self.assertEqual(worktree_env.deploy_env("feat"), {"BOOSTER_DEPLOY_ROOT": wt})
            self.assertEqual(self._select()[2], "")
            worktree_env.os.environ["BOOSTER_DEPLOY_ROOT"] = "/mine"
            self.assertEqual(worktree_env.deploy_env("feat"), {})

    def test_no_set_says_nothing(self) -> None:
        self._worktree("IsaacLab")
        self.assertEqual(self._select(""), ([""], [], ""))


if __name__ == "__main__":
    unittest.main()
