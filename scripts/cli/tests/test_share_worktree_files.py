"""share_worktree_files.py: worktrees hold links to one read-only copy of each large data file, made by a git hook."""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import share_worktree_files as swf

BIG = 200_000


class ShareTest(unittest.TestCase):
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
        self.repo = self.root / "repo"
        self.git(self.root, "init", "-q", "-b", "main", str(self.repo))
        self.write("mesh.stl", b"m" * BIG)
        self.write("robot.usd", b"u" * BIG)
        self.write("small.stl", b"s")
        self.commit("first")

    def git(self, cwd: Path, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout

    def write(self, name: str, content: bytes) -> None:
        (self.repo / name).write_bytes(content)

    def commit(self, message: str) -> None:
        self.git(self.repo, "add", "-A")
        self.git(self.repo, "commit", "-qm", message)

    def worktree(self, name: str, ref: str = "HEAD") -> Path:
        path = self.root / name
        self.git(self.repo, "worktree", "add", "-q", "--detach", str(path), ref)
        return path

    def test_new_worktrees_share_large_data_and_nothing_else(self) -> None:
        self.assertTrue(swf.install(self.repo))
        a, b = self.worktree("a"), self.worktree("b")
        self.assertTrue(os.path.samefile(a / "mesh.stl", b / "mesh.stl"))
        for name in ("robot.usd", "small.stl"):
            self.assertFalse(os.path.samefile(a / name, b / name), name)
            self.assertTrue(os.access(a / name, os.W_OK), name)
        self.assertFalse(os.path.samefile(self.repo / "mesh.stl", a / "mesh.stl"))
        self.assertTrue(os.access(self.repo / "mesh.stl", os.W_OK))
        for w in (a, b):
            self.assertEqual(self.git(w, "status", "--porcelain"), "")

    @unittest.skipIf(os.geteuid() == 0, "root writes read-only files")
    def test_a_write_in_place_fails_and_a_replacement_stays_in_its_worktree(self) -> None:
        swf.install(self.repo)
        a, b = self.worktree("a"), self.worktree("b")
        with self.assertRaises(PermissionError):
            (a / "mesh.stl").write_bytes(b"x")
        (a / "mesh.stl").unlink()
        (a / "mesh.stl").write_bytes(b"x" * BIG)
        self.assertEqual((b / "mesh.stl").read_bytes(), b"m" * BIG)
        self.assertEqual(self.git(a, "status", "--porcelain").split(), ["M", "mesh.stl"])

    def test_a_modified_file_is_left_alone(self) -> None:
        a, b = self.worktree("a"), self.worktree("b")
        (a / "mesh.stl").write_bytes(b"x" * BIG)
        swf.share(a)
        swf.share(b)
        self.assertEqual((a / "mesh.stl").read_bytes(), b"x" * BIG)
        self.assertEqual((b / "mesh.stl").read_bytes(), b"m" * BIG)

    def test_switching_commits_takes_each_commits_file(self) -> None:
        self.write("mesh.stl", b"n" * BIG)
        self.commit("second")
        swf.install(self.repo)
        a, b = self.worktree("a"), self.worktree("b", "HEAD~1")
        self.assertEqual((b / "mesh.stl").read_bytes(), b"m" * BIG)
        self.git(b, "checkout", "-q", "main~0")
        self.assertEqual((b / "mesh.stl").read_bytes(), b"n" * BIG)
        self.assertTrue(os.path.samefile(a / "mesh.stl", b / "mesh.stl"))

    def test_linking_another_worktree_leaves_the_index_fresh(self) -> None:
        swf.install(self.repo)
        a = self.worktree("a")
        self.worktree("b")
        self.assertEqual(self.git(a, "diff-files", "--name-only"), "")  # diff-files compares stat data only

    def test_a_copy_no_worktree_uses_is_dropped(self) -> None:
        swf.install(self.repo)
        a = self.worktree("a")
        store = self.repo / ".git" / swf.STORE
        self.assertEqual(len(list(store.iterdir())), 1)
        self.git(self.repo, "worktree", "remove", str(a))
        self.git(self.repo, "rm", "-q", "mesh.stl")
        self.commit("no mesh")
        self.worktree("b")
        self.assertEqual(list(store.iterdir()), [])

    def test_install_shares_existing_worktrees_and_reports_the_bytes(self) -> None:
        a, b = self.worktree("a"), self.worktree("b")
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["share", "--install", str(self.repo)]), contextlib.redirect_stdout(out):
            swf.main()
        self.assertTrue(os.path.samefile(a / "mesh.stl", b / "mesh.stl"))
        self.assertIn("0.0 GB", out.getvalue())
        self.assertEqual(swf.share(a), 0)

    def test_another_post_index_change_hook_is_kept(self) -> None:
        hook = self.repo / ".git" / "hooks" / swf.HOOK
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\necho mine\n")
        self.assertFalse(swf.install(self.repo))
        self.assertIn("mine", hook.read_text())

    @unittest.skipUnless(shutil.which("git-lfs"), "needs git-lfs")
    def test_lfs_files_link_to_the_repos_lfs_objects(self) -> None:
        self.git(self.repo, "lfs", "install")
        self.git(self.repo, "lfs", "track", "*.pt")
        self.write("policy.pt", b"p" * BIG)
        self.commit("policy")
        swf.install(self.repo)
        a, b = self.worktree("a"), self.worktree("b")
        objects = [p for p in (self.repo / ".git" / "lfs" / "objects").rglob("*") if p.is_file()]
        self.assertEqual(len(objects), 1)
        for w in (a, b):
            self.assertTrue(os.path.samefile(w / "policy.pt", objects[0]))
            self.assertEqual(self.git(w, "status", "--porcelain"), "")
        self.git(a, "lfs", "checkout")
        (a / "policy.pt").unlink()
        self.git(a, "checkout", "--", "policy.pt")
        self.assertEqual((a / "policy.pt").read_bytes(), b"p" * BIG)
        self.assertEqual(objects[0].read_bytes(), b"p" * BIG)


if __name__ == "__main__":
    unittest.main()
