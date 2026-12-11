"""A training run that starts PhysX without naming it refuses to, on any staged code line; relaunches keep theirs."""

import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as ev
import move
import physics_guard
from inventory import Pool

MANAGER = """
class OvPhysxManager:
    @classmethod
    def _prepare_stage_creation(cls):
        pass

    @classmethod
    def initialize(cls, context):
        print("physx up", context)
"""

# what the simulation context does: the configured manager class, prepared, then initialized; DECLARE stands in
# for the Hydra wrapper appending a task's declared backend
TRAIN = """
import sys
import helper
if "DECLARE" in sys.argv:
    sys.argv.append("physics=physx")
from isaaclab_ov.physics.ovphysx_manager import OvPhysxManager
manager = OvPhysxManager
manager._prepare_stage_creation()
manager.initialize("ctx")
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

    def test_a_run_that_never_names_physics_refuses_physx_and_says_the_guard_was_live(self) -> None:
        out = self.run_guarded("--task", "fb_explore/T2-MotionTracking-v0")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("resolved to PhysX", out.stderr)
        self.assertNotIn("physx up", out.stdout)
        self.assertIn("[res] physics guard: armed", out.stdout)
        self.assertIn("OvPhysxManager._prepare_stage_creation refuses", out.stdout, "the log shows what it patched")

    def test_an_explicit_physics_choice_runs_as_asked(self) -> None:
        out = self.run_guarded("--task", "x", "physics=physx")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("physx up ctx", out.stdout)
        self.assertIn("trained 7 ['--task', 'x', 'physics=physx']", out.stdout)

    def test_a_backend_the_task_declares_is_named_by_the_time_physx_starts(self) -> None:
        out = self.run_guarded("--task", "x", "DECLARE")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("physx up ctx", out.stdout)

    def test_only_training_runs_are_guarded(self) -> None:
        self.assertTrue(physics_guard.guards("resources/hcrl_isaaclab/scripts/train.py"))
        self.assertFalse(physics_guard.guards("resources/hcrl_isaaclab/scripts/video_logger.py"))

    def test_the_box_runner_starts_train_under_the_guard(self) -> None:
        t = ev.make_target(Pool("larg", "ssh", {"user": "u"}), "box", 2)
        self.assertIn("physics guard", ev.runner_script(t, "/s", "/w/scripts/train.py", [], []))
        self.assertNotIn("physics guard", ev.runner_script(t, "/s", "/w/scripts/play.py", [], []))


class KeepPhysicsTest(unittest.TestCase):
    NEWTON = {"sim": {"physics": {"class_type": "isaaclab_newton.physics.mjwarp_manager:NewtonMJWarpManager"}}}

    def test_a_dumped_env_cfg_names_its_preset(self) -> None:
        self.assertEqual(physics_guard.preset_of(self.NEWTON), "newton_mjwarp")
        physx = {"sim": {"physics": {"class_type": "isaaclab_ov.physics.ovphysx_manager:OvPhysxManager"}}}
        self.assertEqual(physics_guard.preset_of(physx), "physx")
        self.assertIsNone(physics_guard.preset_of({"sim": {"dt": 0.005}}), "an Isaac Lab 2 cfg records none")

    def test_a_relaunch_names_the_backend_the_run_trained_with(self) -> None:
        run = types.SimpleNamespace(config={"env_cfg": self.NEWTON})
        api = mock.Mock(return_value=mock.Mock(run=mock.Mock(return_value=run)))
        with mock.patch.dict(sys.modules, {"wandb": types.SimpleNamespace(Api=api)}):
            args = move.keep_physics(["--task", "T"], "https://wandb.ai/e/p/runs/abc")
        self.assertEqual(args, ["--task", "T", "physics=newton_mjwarp"])
        api.return_value.run.assert_called_once_with("e/p/abc")

    def test_a_relaunch_that_already_names_physics_keeps_it(self) -> None:
        with mock.patch.dict(sys.modules, {"wandb": None}):  # no W&B call
            self.assertEqual(move.keep_physics(["physics=physx"], "https://wandb.ai/e/p/runs/abc"), ["physics=physx"])


if __name__ == "__main__":
    unittest.main()
