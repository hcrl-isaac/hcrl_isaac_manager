"""A training launch that names no physics backend refuses to start PhysX, on any staged code line."""

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as ev
import physics_guard
from inventory import Pool

MANAGER = """
class OvPhysxManager:
    @classmethod
    def _prepare_stage_creation(cls):
        pass

    @classmethod
    def initialize(cls, context):
        print("physx up")
"""

# what the simulation context does: the configured manager class, prepared, then initialized
TRAIN = """
import sys
import helper
from isaaclab_ov.physics.ovphysx_manager import OvPhysxManager
manager = OvPhysxManager
manager._prepare_stage_creation()
manager.initialize(None)
print("trained", helper.VALUE, sys.argv[1:])
"""


class GuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.d = Path(tempfile.mkdtemp())
        pkg = self.d / "site" / "isaaclab_ov" / "physics"
        pkg.mkdir(parents=True)
        (pkg.parent / "__init__.py").write_text("")
        (pkg / "__init__.py").write_text("")
        (pkg / "ovphysx_manager.py").write_text(textwrap.dedent(MANAGER))
        scripts = self.d / "scripts"
        scripts.mkdir()
        (scripts / "train.py").write_text(textwrap.dedent(TRAIN))
        (scripts / "helper.py").write_text("VALUE = 7\n")

    def run_guarded(self, *args: str) -> subprocess.CompletedProcess:
        env = {"PYTHONPATH": str(self.d / "site"), "PATH": "/usr/bin:/bin"}
        script = str(self.d / "scripts" / "train.py")
        return subprocess.run([sys.executable, "-c", physics_guard.CODE, script, *args],
                              capture_output=True, text=True, env=env, cwd=self.d)  # fmt: skip

    def test_a_run_that_names_no_physics_refuses_physx(self) -> None:
        out = self.run_guarded("--task", "hhlm/T2-MotionTracking-v0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("resolved to PhysX", out.stderr)
        self.assertNotIn("physx up", out.stdout)

    def test_an_explicit_physics_choice_runs_as_asked(self) -> None:
        out = self.run_guarded("--task", "x", "physics=physx")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("physx up", out.stdout)
        self.assertIn("trained 7 ['--task', 'x', 'physics=physx']", out.stdout)

    def test_only_training_runs_are_guarded(self) -> None:
        self.assertTrue(physics_guard.guards("resources/hcrl_isaaclab/scripts/train.py"))
        self.assertFalse(physics_guard.guards("resources/hcrl_isaaclab/scripts/video_logger.py"))

    def test_the_box_runner_starts_train_under_the_guard(self) -> None:
        t = ev.make_target(Pool("larg", "ssh", {"user": "u"}), "box", 2)
        self.assertIn("physics=", ev.runner_script(t, "/s", "/w/scripts/train.py", [], []))
        self.assertNotIn("_REFUSAL", ev.runner_script(t, "/s", "/w/scripts/play.py", [], []))


if __name__ == "__main__":
    unittest.main()
