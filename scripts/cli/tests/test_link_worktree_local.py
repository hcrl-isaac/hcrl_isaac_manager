"""link_worktree_local.py: a new manager worktree links the main checkout's resources/, ilab and local config."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import link_worktree_local as lwl


class LinkTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        identity = {f"GIT_{who}_{k}": "t@t" for who in ("AUTHOR", "COMMITTER") for k in ("NAME", "EMAIL")}
        # a caller's GIT_DIR (the suite run from a hook) would point every command here at that repo
        for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE"):
            identity[name] = ""
        env = {k: v for k, v in {**os.environ, **identity}.items() if v}
        env["GIT_CONFIG_GLOBAL"] = str(self.root / "gitconfig")
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.repo = self.root / "manager"
        self.git(self.root, "init", "-q", "-b", "main", str(self.repo))
        (self.repo / ".gitignore").write_text((Path(lwl.__file__).parents[1] / ".gitignore").read_text())
        self.git(self.repo, "add", "-A")
        self.git(self.repo, "commit", "-qm", "first")
        for rel in ("resources/hcrl_isaaclab", "ilab/bin", "scripts/cluster/config/tacc"):
            (self.repo / rel).mkdir(parents=True)
        for rel in ("workspace.yaml", "scripts/cluster/res/compute.local.toml"):
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text("main")

    def git(self, cwd: Path, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout

    def worktree(self, name: str) -> Path:
        path = self.root / name
        self.git(self.repo, "worktree", "add", "-q", "-b", name, str(path))
        return path

    def test_hook_links_what_main_has_and_git_ignores_the_links(self) -> None:
        self.assertTrue(lwl.install(self.repo))
        wt = self.worktree("wt")
        for rel in (
            "resources",
            "ilab",
            "workspace.yaml",
            "scripts/cluster/config",
            "scripts/cluster/res/compute.local.toml",
        ):
            self.assertTrue((wt / rel).is_symlink(), rel)
            self.assertEqual((wt / rel).resolve(), (self.repo / rel).resolve())
        for rel in ("gitman.yaml", "CLAUDE.local.md", "scripts/ray/.env.ray"):
            self.assertFalse(os.path.lexists(wt / rel), rel)  # main has none
        self.assertEqual(self.git(wt, "status", "--porcelain"), "")

    def test_keeps_the_worktrees_own_files_and_leaves_main_alone(self) -> None:
        wt = self.worktree("wt")
        (wt / "workspace.yaml").write_text("own")
        made = lwl.link(wt)
        self.assertIn("resources", made)
        self.assertNotIn("workspace.yaml", made)
        self.assertEqual((wt / "workspace.yaml").read_text(), "own")
        self.assertEqual(lwl.link(self.repo), [])
        self.assertFalse((self.repo / "resources").is_symlink())
        self.assertEqual(lwl.link(wt), [])  # a second run links nothing new

    def test_someone_elses_hook_is_kept(self) -> None:
        hook = self.repo / ".git" / "hooks" / lwl.HOOK
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\necho mine\n")
        self.assertFalse(lwl.install(self.repo))
        self.assertEqual(hook.read_text(), "#!/bin/sh\necho mine\n")
        hook.unlink()
        self.assertTrue(lwl.install(self.repo))
        self.assertTrue(lwl.install(self.repo))  # its own hook is rewritten in place


if __name__ == "__main__":
    unittest.main()
