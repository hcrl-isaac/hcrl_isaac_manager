"""`pls run --on <card>` (evaluate.py) with stubs and no GPU: argument checks, pool refusal, checkpoints, code snapshots, lease release,
timeouts and exit status. ssh pools run against a stub `ssh` that executes locally, so rsync and the remote shell
commands are real."""

import argparse
import contextlib
import dataclasses
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import mock

RES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RES))
import checkpoints as ck
import detach
import evaluate as ev
import follow
import leases as ls
import res
from inventory import Pool
from probe import Card, Report

SCRIPT = """import os, sys, time
print("ARGV", sys.argv[1:])
for k in ("CKPT_A", "MODE", "CUDA_VISIBLE_DEVICES", "RES_EVAL_DEVICE"):
    print(k, os.environ.get(k, "-"))
print("TMPDIR", os.environ["TMPDIR"])
print("PP", os.environ["PYTHONPATH"])
print("PID", os.getpid(), flush=True)
if os.environ.get("CKPT_A"):
    print("CKPT_A_CONTENT", open(os.environ["CKPT_A"]).read())
mode = os.environ.get("MODE", "")
if mode == "fail":
    sys.exit(3)
if mode == "traceback":
    print("Traceback (most recent call last):")
if mode == "hang":
    time.sleep(120)
if mode == "chatty":
    while True:
        print("tick", flush=True)
        time.sleep(0.1)
"""

SSH_STUB = """#!/usr/bin/env bash
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-J|-i|-p|-l|-F|-E|-c|-m|-L|-R|-D|-W|-b|-e|-S|-w|-Q|-B) shift 2 ;;
        -*) shift ;;
        *) shift; break ;;
    esac
done
exec bash -c "$*"
"""


def _alive(pid: int) -> bool:
    """True while ``pid`` runs; an exited child this test process has not reaped yet is a zombie, not alive."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):  # exited between the two checks
        return False
    except (OSError, IndexError):
        return True
    return state not in ("Z", "X")


def _git_repo(path: Path) -> None:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(path), "config", k, v], check=True)
    (path / "mod.py").write_text("x = 1\n")
    (path / "old_mod.py").write_text("y = 1\n")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], check=True)


class Isolated(unittest.TestCase):
    """Every test gets its own checkpoint cache and lease store."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.patches = [
            mock.patch.object(ev, "CKPT_CACHE", self.tmp / "cache" / "checkpoints"),
            mock.patch.object(ls, "STORE", self.tmp / "leases.json"),
            mock.patch.object(ev, "wandb_env", return_value={}),
            mock.patch.object(ev, "prune_ssh_runs"),  # detached: it would outlive the test (test_prune.py runs it)
            mock.patch.object(detach, "_scope", return_value=[]),  # systemd can keep a test run's emptied scope
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()
        subprocess.run(["chmod", "-R", "u+w", str(self.tmp)], check=False)  # snapshots are read-only
        shutil.rmtree(self.tmp)


class CheckpointRefTest(unittest.TestCase):
    def test_wandb_url_with_iteration(self) -> None:
        ref = ck.parse("https://wandb.ai/ent/proj/runs/d1tafrx7@5999")
        self.assertEqual((ref.name, ref.run_path, ref.model), ("CHECKPOINT", "ent/proj/d1tafrx7", "model_5999.pt"))

    def test_forge_wandb_url(self) -> None:
        ref = ck.parse("https://forge.coreweave.com/wandb/ent/proj/runs/k4n3bist@200")
        self.assertEqual((ref.run_path, ref.model), ("ent/proj/k4n3bist", "model_200.pt"))

    def test_named_run_path_takes_latest(self) -> None:
        ref = ck.parse("REORIENT_CKPT=ent/proj/d1tafrx7")
        self.assertEqual((ref.name, ref.run_path, ref.model), ("REORIENT_CKPT", "ent/proj/d1tafrx7", ""))

    def test_local_path(self) -> None:
        with tempfile.NamedTemporaryFile() as f:
            self.assertEqual(ck.parse(f"A={f.name}").local, f.name)

    def test_nonsense_is_refused(self) -> None:
        for bad in ("no/such", "A=", "ent/proj/run@x", "./missing.pt"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ck.parse(bad)

    def test_duplicate_names_are_refused(self) -> None:
        with self.assertRaises(SystemExit):
            ev.parse_checkpoints(["ent/proj/a", "ent/proj/b"])

    def test_bad_env_pair_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            ev.parse_env(["1BAD=x"])

    def test_wandb_ref_downloads_through_the_ilab_helper(self) -> None:
        with tempfile.NamedTemporaryFile() as f:
            done = mock.Mock(returncode=0, stdout=f"progress\n{f.name}\n", stderr="")
            with (
                mock.patch.object(ev.subprocess, "run", return_value=done) as run,
                mock.patch.object(ev, "wandb_env", return_value={}),
            ):
                path = ev.fetch_checkpoint(ck.parse("ent/proj/run1@7"))
            self.assertEqual(path, f.name)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[-2:], ["ent/proj/run1", "model_7.pt"])
            self.assertTrue(cmd[1].endswith("checkpoints.py"))


class TargetTest(unittest.TestCase):
    def test_ray_refuses_with_a_pointer(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            ev.make_target(Pool("p", "ray", {}), "h", 0)
        self.assertIn("pls run --on ray", str(cm.exception.code))

    def test_a_slurm_card_needs_its_job(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            ev.make_target(Pool("amd-rtx", "slurm", {"login": "u@login"}), "c571-003", 3)
        self.assertIn("running job", str(cm.exception.code))

    def test_slurm_target_stages_under_the_cluster_artifacts(self) -> None:
        with mock.patch.object(ev, "profile_value", return_value="/work/u/isaaclab"):
            t = ev.make_target(Pool("amd-rtx", "slurm", {"login": "u@login"}), "c571-003", 3, "3557743", "GPU-ab")
        self.assertEqual((t.ssh, t.workspace, t.scratch, t.job, t.uuid), (
            "u@login", "/work/u/isaaclab", "/work/u/isaaclab/artifacts", "3557743", "GPU-ab"
        ))  # fmt: skip
        self.assertIn("ControlPath", " ".join(t.ssh_opts), "a TACC login is reached over its master only")
        self.assertEqual(ev.container_path(t, "/work/u/isaaclab/artifacts/res-eval/x/ckpt/A/m.pt"),
                         "/workspace/artifacts/res-eval/x/ckpt/A/m.pt")  # fmt: skip

    def test_ssh_target_uses_pool_settings(self) -> None:
        t = ev.make_target(Pool("larg", "ssh", {"user": "u", "domain": "cs.x"}), "hazard", 2)
        want = ("u@hazard.cs.x", "/var/local/u/hcrl_isaac_manager", "/var/local/u", "cvd")
        self.assertEqual((t.ssh, t.workspace, t.scratch, t.pin), want)

    def test_a_box_run_leaves_its_exit_code_in_its_stage_as_a_slurm_run_does(self) -> None:
        """A detached run's watch ends on <stage>/status, so a box runner must write it on every exit."""
        with tempfile.TemporaryDirectory() as d:
            t = ev.make_target(Pool("a", "ssh", {"user": "u"}), "h", 2)
            runner = ev.runner_script(t, d, "x.py", [], [])
            traps = "\n".join(line for line in runner.splitlines() if line.startswith("trap "))
            self.assertIn(f"{d}/status", traps)
            subprocess.run(["bash", "-c", f"{traps}\nexit 3"], check=False)
            self.assertEqual(Path(d, "status").read_text().strip(), "3")
            # a stop signals the run's whole group mid-run: its status names the signal, never 0
            proc = subprocess.Popen(["bash", "-c", f"{traps}\nsleep 30"], start_new_session=True)
            time.sleep(0.5)
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(10)
            self.assertEqual(Path(d, "status").read_text().strip(), "143")

    def test_device_pinning_leaves_the_mask_off(self) -> None:
        t = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pepi", 2)
        runner = ev.runner_script(t, "/s", "x.py", [], [])
        self.assertIn("unset CUDA_VISIBLE_DEVICES; export RES_EVAL_DEVICE=cuda:2", runner)
        cvd = ev.runner_script(ev.make_target(Pool("a", "ssh", {"user": "u"}), "h", 2), "/s", "x.py", [], [])
        self.assertIn("export CUDA_VISIBLE_DEVICES=2 RES_EVAL_DEVICE=cuda:0", cvd)
        self.assertNotIn("CUDA numbers", runner)  # no UUID to check against
        self.assertIn("export CUDA_DEVICE_ORDER=PCI_BUS_ID\n", runner)
        self.assertIn("export CUDA_DEVICE_ORDER=PCI_BUS_ID\n", cvd)
        cvd = ev.runner_script(
            ev.make_target(Pool("a", "ssh", {"user": "u"}), "h", 2, uuid="GPU-ab"), "/s", "x.py", [], []
        )
        self.assertIn("export CUDA_VISIBLE_DEVICES=GPU-ab RES_EVAL_DEVICE=cuda:0", cvd)

    def test_device_pinning_starts_only_once_cuda_numbers_the_card_as_nvidia_smi_does(self) -> None:
        t = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pogba", 3, uuid="GPU-ab")
        tmp = Path(tempfile.mkdtemp())
        for listed, rc, said in (("3", 0, ""), ("2", 97, "not starting on another card"), ("", 0, "assuming")):
            fake = tmp / "py"
            fake.write_text(f"#!/bin/sh\n{'echo ' + listed if listed else 'exit 1'}\n")
            fake.chmod(0o755)
            with mock.patch.object(ev, "ORDINAL_POLL_S", 0), mock.patch.object(ev, "ORDINAL_WAIT_S", 0):
                lines = ev._ordinal_lines(t)
            res = subprocess.run(["bash", "-c", f"py={fake}\n{lines}"], capture_output=True, text=True)
            self.assertEqual(res.returncode, rc, res.stdout + res.stderr)
            self.assertIn(said, res.stdout)
        self.assertIn(ev._ordinal_lines(t), ev.runner_script(t, "/s", "x.py", [], []))

    def test_a_tool_venv_is_keyed_by_its_extras_requirements(self) -> None:
        repo = Path(tempfile.mkdtemp())
        pyproject = repo / "pyproject.toml"
        pyproject.write_text('[project]\nname = "s"\n[project.optional-dependencies]\nmjx = ["jax==0.11.2", "optax"]\n')
        path, reqs, python = ev.tool_venv("hcrl_sim2real[mjx]", {"hcrl_sim2real": str(repo)}, "/var/local/u")
        self.assertTrue(path.startswith("/var/local/u/res-eval/venvs/hcrl_sim2real-mjx-"))
        self.assertEqual((reqs, python), (["jax==0.11.2", "optax"], ev.TOOL_VENV_PYTHON))
        pyproject.write_text(pyproject.read_text().replace("0.11.2", "0.11.3"))
        bumped = ev.tool_venv("hcrl_sim2real[mjx]", {"hcrl_sim2real": str(repo)}, "/var/local/u")[0]
        self.assertNotEqual(bumped, path)
        with mock.patch.object(ev, "TOOL_VENV_PYTHON", "3.13"):  # the interpreter version is part of the key
            other = ev.tool_venv("hcrl_sim2real[mjx]", {"hcrl_sim2real": str(repo)}, "/var/local/u")[0]
        self.assertNotEqual(other, bumped)
        pyproject.write_text(pyproject.read_text() + '[tool.pls.venv.mjx]\npython = "3.11"\n')
        path11, _, python = ev.tool_venv("hcrl_sim2real[mjx]", {"hcrl_sim2real": str(repo)}, "/var/local/u")
        self.assertEqual(python, "3.11")
        self.assertNotEqual(path11, bumped)
        pyproject.write_text(pyproject.read_text().replace('"3.11"', '"latest"'))
        with self.assertRaises(SystemExit):
            ev.tool_venv("hcrl_sim2real[mjx]", {"hcrl_sim2real": str(repo)}, "/var/local/u")
        for spec, code in (("hcrl_sim2real", {}), ("x[mjx]", {"hcrl_sim2real": str(repo)}),
                           ("hcrl_sim2real[cuda]", {"hcrl_sim2real": str(repo)})):  # fmt: skip
            with self.assertRaises(SystemExit):
                ev.tool_venv(spec, code, "/var/local/u")

    def test_a_tool_venv_run_builds_once_and_runs_its_python(self) -> None:
        t = ev.make_target(Pool("larg", "ssh", {"user": "u"}), "hazard", 1)
        venv = ("/var/local/u/res-eval/venvs/r-mjx-abc", ["jax[cuda12]==0.11.2", "scipy"], "3.12")
        runner = ev.runner_script(t, "/s", "", [], ["/s/code/r"], command=True, venv=venv)
        self.assertIn("py=/var/local/u/res-eval/venvs/r-mjx-abc/bin/python", runner)
        self.assertIn("'jax[cuda12]==0.11.2' scipy", runner)
        self.assertIn("venv -q --python 3.12 ", runner)
        self.assertNotIn("ilab/bin/python", runner)
        self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)
        self.assertIn("ilab/bin/python", ev.runner_script(t, "/s", "x.py", [], []))

    def test_runners_default_openblas_to_one_thread(self) -> None:
        """Kit's startup fork crashes in OpenBLAS's atfork thread shutdown when scipy loaded first."""
        box = ev.runner_script(ev.make_target(Pool("larg", "ssh", {"user": "u"}), "pogba", 1), "/s", "x.py", [], [])
        slurm = ev.slurm_runner_script(
            ev.Target("horizon", "slurm", "c1", 0, "u@login", "/w", "/w/artifacts", job="7", uuid="GPU-a"),
            "/x",
            "/s.py",
            [],
            "/c",
        )
        for runner in (box, slurm):
            self.assertIn('export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"', runner)
            self.assertRegex(runner, r"export [^\n]*\bPYTHONFAULTHANDLER=1\b")  # a segfault prints the Python stack
            self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)

    def test_an_install_root_runs_its_venv_python_on_a_clean_path(self) -> None:
        t = ev.make_target(Pool("larg", "ssh", {"user": "u"}), "pogba", 1)
        runner = ev.runner_script(t, "/s", "x.py", [], ["/s/code/r"], root="/var/local/u/isaac3")
        self.assertIn("py=/var/local/u/isaac3/venv/bin/python", runner)
        self.assertIn('export PATH="${py%/*}:/usr/bin:/bin"', runner, "torch.compile needs a PATH without LARG's dirs")
        self.assertIn("export PYTHONPATH=/s/code/r", runner, "the shipped code, not the root's own copies")
        self.assertNotIn("ilab/bin/python", runner)
        self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)

    def test_device_placeholder_follows_the_hosts_pinning(self) -> None:
        cvd = ev.make_target(Pool("a100", "ssh", {"user": "u", "pin": "cvd"}), "mckennie", 2)
        dev = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pepi", 2)
        with mock.patch.object(ev, "profile_value", return_value="/work/u/isaaclab"):  # no cluster profile in CI
            slurm = ev.make_target(Pool("amd-rtx", "slurm", {"login": "u@login"}), "c571-003", 3, "1", "GPU-ab")
        args = ["--device", "{DEVICE}", "agent.device={DEVICE}"]
        self.assertEqual(ev.fill_device(args, cvd), ["--device", "cuda:0", "agent.device=cuda:0"])
        self.assertEqual(ev.fill_device(args, dev), ["--device", "cuda:2", "agent.device=cuda:2"])
        self.assertEqual(ev.fill_device(args, slurm)[1], "cuda:0", "a SLURM card is pinned by UUID")

    def test_a_hand_written_device_for_another_card_is_refused(self) -> None:
        cvd = ev.make_target(Pool("a100", "ssh", {"user": "u", "pin": "cvd"}), "mckennie", 2)
        dev = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pepi", 2)
        with self.assertRaises(SystemExit) as cm:
            ev.fill_device(["--device", "cuda:2"], cvd)  # an invalid ordinal there
        self.assertIn("{DEVICE}", str(cm.exception.code))
        with self.assertRaises(SystemExit):
            ev.fill_device(["--device", "cuda:0"], dev)  # silently another user's card there
        self.assertEqual(ev.fill_device(["--device", "cuda:2"], dev), ["--device", "cuda:2"], "the right one is kept")

    def test_a_time_limit_wraps_the_runner_in_a_group_killing_watcher(self) -> None:
        t = ev.make_target(Pool("desk", "ssh", {"user": "u"}), "box", 0)
        runner = ev.runner_script(t, "/s", "x.py", [], [], limit=7200)
        self.assertIn("setsid bash -c", runner)
        self.assertIn("limit $$ 7200 2h 0 /s/log 0s 120 /s 'SimulationContext cleared'", runner)
        self.assertIn('kill -TERM -- -"$p"', runner)
        self.assertIn('kill -KILL -- -"$p"', runner)
        self.assertLess(runner.index("limit $$"), runner.index('"$py" x.py'), "the watcher starts before the run")
        self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)
        self.assertIn("limit $$ 0 0s 0 /s/log", ev.runner_script(t, "/s", "x.py", [], []), "no limit: shutdown only")

    def _hung_run(self, d: str, before: str) -> str:
        """Run the box runner's traps and watcher over a script that prints ``before`` and the cleared line, then
        hangs; returns its recorded status."""
        t = ev.make_target(Pool("desk", "ssh", {"user": "u"}), "box", 0)
        runner = ev.runner_script(t, d, "x.py", [], [])
        traps = "\n".join(line for line in runner.splitlines() if line.startswith("trap "))
        with mock.patch.object(ev, "SHUTDOWN_S", 2):
            watch = ev._limit_lines(d, 0)
        hang = f"echo {shlex.quote(before)} >> {d}/log; echo 'SimulationContext cleared' >> {d}/log; sleep 300"
        proc = subprocess.Popen(
            ["bash", "-c", f"{traps}\n{watch}\n{hang}"], start_new_session=True, stderr=subprocess.DEVNULL
        )
        self.addCleanup(lambda: proc.poll() is None and os.killpg(proc.pid, signal.SIGKILL))
        proc.wait(30)
        return Path(d, "status").read_text().strip()

    def test_a_run_hung_in_shutdown_after_its_work_is_ended_as_finished(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._hung_run(d, '{"success": 0.8}'), "0")
            self.assertIn("still shutting down", Path(d, "log").read_text())

    def test_a_hung_shutdown_after_a_traceback_still_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._hung_run(d, "Traceback (most recent call last):"), "1")

    def test_a_run_that_exits_itself_keeps_its_own_code_and_train_runs_are_left_to_their_watch(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            t = ev.make_target(Pool("desk", "ssh", {"user": "u"}), "box", 0)
            runner = ev.runner_script(t, d, "x.py", [], [])
            traps = "\n".join(line for line in runner.splitlines() if line.startswith("trap "))
            Path(d, "finished").write_text("0\n")  # judged just as the run crashed on its own
            subprocess.run(["bash", "-c", f"{traps}\nexit 3"], check=False)
            self.assertEqual(Path(d, "status").read_text().strip(), "3")
            self.assertIn("limit $$ 0 0s 0 /s/log 0s 0 /s", ev.runner_script(t, "/s", "x.py", [], [], shutdown=False))

    def test_a_recorder_retrying_a_failed_worker_is_not_ended_as_finished(self) -> None:
        """A failed worker's printed tail holds the cleared line, and its retry prints nothing while it renders."""
        script = "hcrl_isaaclab:scripts/video_recorder.py"
        t = ev.make_target(Pool("desk", "ssh", {"user": "u"}), "box", 0)
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(ev, "SHUTDOWN_S", 2):
                runner = ev.runner_script(t, d, "x.py", [], [], shutdown=ev.checks_shutdown(script))
            traps = "\n".join(line for line in runner.splitlines() if line.startswith("trap "))
            watch = runner[runner.index("setsid bash -c") : runner.rindex("< /dev/null &") + len("< /dev/null &")]
            tail = "CUDA out of memory\nSimulationContext cleared\n[recorder] === e/p/r ==="
            retry = f"echo {shlex.quote(tail)} >> {d}/log; sleep 6; exit 3"
            subprocess.run(["bash", "-c", f"{traps}\n{watch}\n{retry}"], start_new_session=True, timeout=30)
            self.assertEqual(Path(d, "status").read_text().strip(), "3", "the recorder's own exit code")
            self.assertNotIn("still shutting down", Path(d, "log").read_text())

    def test_only_scripts_whose_silence_may_be_work_skip_the_shutdown_check(self) -> None:
        self.assertFalse(ev.checks_shutdown("hcrl_isaaclab:scripts/video_recorder.py"))
        self.assertFalse(ev.checks_shutdown("/w/scripts/train.py"))
        self.assertTrue(ev.checks_shutdown("hcrl_isaaclab:scripts/video_logger.py"), "it runs Kit itself")
        self.assertTrue(ev.checks_shutdown("train.py", command=True))

    def test_the_slurm_runner_ends_a_hung_shutdown_too(self) -> None:
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", "/w", "/w/artifacts", job="35", uuid="GPU-ab")
        runner = ev.slurm_runner_script(t, "/x", "/workspace/ext/r/s.py", [], "/c")
        self.assertIn("grep -qF 'SimulationContext cleared'", runner)
        self.assertIn('[ -n "$finished" ] && rc=0', runner)
        self.assertIn("if false && tail", ev.slurm_runner_script(t, "/x", "/s.py", [], "/c", shutdown=False))
        self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)

    def test_max_hours_caps_the_timeout(self) -> None:
        pool = Pool("desk", "ssh", {"user": "u", "max_hours": 2})
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ev.pool_timeout(pool, 0), 7200)
        self.assertIn("running with --timeout 2h", err.getvalue())
        self.assertEqual(ev.pool_timeout(pool, 3600), 3600)
        with self.assertRaises(SystemExit) as cm:
            ev.pool_timeout(pool, 3 * 3600)
        self.assertIn("over pool desk's max_hours 2", str(cm.exception.code))
        self.assertEqual(ev.pool_timeout(Pool("p", "ssh", {"user": "u"}), 0), 0, "no setting, no limit")

    def test_a_launcher_script_without_device_gets_the_leased_card(self) -> None:
        """Every card stays visible on a device-pinned box, so Isaac's default (cuda:0) is another card."""
        cvd = ev.make_target(Pool("a100", "ssh", {"user": "u", "pin": "cvd"}), "mckennie", 2)
        dev = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pepi", 2)
        dev0 = ev.make_target(Pool("a40", "ssh", {"user": "u", "pin": "device"}), "pepi", 0)
        args = ["--task", "T", "agent.x=1"]
        self.assertEqual(ev.fill_device(args, dev, launcher=True), ["--device", "cuda:2", *args])
        self.assertEqual(ev.fill_device(args, dev), args, "a script without launcher args is left alone")
        self.assertEqual(ev.fill_device(args, cvd, launcher=True), args, "CUDA_VISIBLE_DEVICES already pins it")
        self.assertEqual(ev.fill_device(args, dev0, launcher=True), args, "card 0 is the default")
        given = ["--device={DEVICE}", "--task", "T"]
        self.assertEqual(ev.fill_device(given, dev, launcher=True), ["--device=cuda:2", "--task", "T"])

    def test_launcher_scripts_are_recognised_by_their_launcher_args(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            train, plain = os.path.join(d, "train.py"), os.path.join(d, "plot.py")
            Path(train).write_text("cli_args.add_app_launcher_args(parser)\n")
            Path(plain).write_text("print(1)\n")
            self.assertTrue(ev._takes_launcher_args(train))
            self.assertFalse(ev._takes_launcher_args(plain))
            self.assertFalse(ev._takes_launcher_args(os.path.join(d, "missing.py")))

    def test_jax_does_not_preallocate_a_shared_card(self) -> None:
        runner = ev.runner_script(ev.make_target(Pool("a", "ssh", {"user": "u"}), "h", 0), "/s", "x.py", [], [])
        self.assertIn('XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"', runner)

    def test_with_needs_a_git_checkout_path(self) -> None:
        repo = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        for spec in ("models-repo", f"other={repo}/nope"):
            with self.assertRaises(SystemExit):
                ev.sibling_args([spec])

    def test_with_ships_a_checkout_found_by_its_variable(self) -> None:
        repo = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        self.assertEqual(ev.sibling_args([f"fb-adapt.x={repo}"]), {"fb-adapt.x": (str(repo), "FB_ADAPT_X_ROOT")})

    def test_with_refuses_a_workspace_repo(self) -> None:
        repo = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        with self.assertRaises(SystemExit) as e:
            ev.sibling_args([f"robot_rl={repo}"], {"robot_rl": "/ws/resources/robot_rl"})
        self.assertIn("--wt", str(e.exception))

    def test_a_bad_pin_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            ev.make_target(Pool("a", "ssh", {"user": "u", "pin": "maybe"}), "h", 0)

    def test_on_an_unknown_host_without_clusters_names_the_backend(self) -> None:
        pools = [Pool("larg", "ssh", {"hosts": ["pepi"]}), Pool("ray", "ray", {})]
        with self.assertRaises(SystemExit) as cm:
            ev.resolve_on("gpub065:0", pools)
        self.assertIn("ray", str(cm.exception.code))

    def test_on_a_cluster_node_is_left_for_the_claim(self) -> None:
        pools = [Pool("larg", "ssh", {"hosts": ["pepi"]}), Pool("delta", "slurm", {})]
        self.assertEqual(ev.resolve_on("gpub065:22681023:0", pools), "gpub065:22681023:0")

    def test_local_names_this_machine(self) -> None:
        pools = [Pool("local", "local", {})]
        self.assertEqual(ev.resolve_on("local:0", pools), f"{os.uname().nodename.split('.')[0]}:0")


class SlurmTest(unittest.TestCase):
    """The SLURM pieces that run here: profile choice and the container runner."""

    def test_the_profile_named_after_the_partition_wins(self) -> None:
        pools = [Pool(n, "slurm", {"login": "u@login"}) for n in ("amd-rtx", "rtx-small", "stampede")]
        label = "stampede3 (amd-rtx, rtx-small, stampede)"
        for partition, want in (("rtx-small\n", "rtx-small"), ("skx\n", "amd-rtx")):
            with self.subTest(partition=partition):
                done = mock.Mock(returncode=0, stdout=partition, stderr="")
                with mock.patch.object(ev.subprocess, "run", return_value=done):
                    self.assertEqual(ev.slurm_profile(label, "3566414", pools).name, want)
        # a hold on a partition no profile submits to runs through its own cluster's profile, not another's
        horizon = Pool("horizon", "slurm", {"login": "u@login1.horizon.tacc.utexas.edu"})
        self.assertEqual(ev.slurm_profile("horizon (gpu-dev)", "127648", [*pools, horizon]).name, "horizon")
        with self.assertRaises(SystemExit) as cm:
            ev.slurm_profile("elsewhere (gpu-dev)", "127648", [*pools, horizon])
        self.assertIn("no cluster profile", str(cm.exception.code))
        # a job neither squeue nor sacct can read (an ended hold's lease) warns and takes the first profile:
        # refusing would end a whole `pls run --watch` over one lease
        gone = mock.Mock(returncode=1, stdout="", stderr="slurm_load_jobs error: Invalid job id")
        with mock.patch.object(ev.subprocess, "run", return_value=gone), mock.patch("sys.stderr") as err:
            self.assertEqual(ev.slurm_profile(label, "3566414", pools).name, "amd-rtx")
        self.assertIn("Invalid job id", "".join(c.args[0] for c in err.write.call_args_list))

    def test_a_with_repo_joins_the_containers_pythonpath_after_its_env(self) -> None:
        t = ev.Target("horizon", "slurm", "c125-013", 0, "u@login", "/w", "/w/artifacts", job="71017", uuid="GPU-a")
        repo = "/workspace/artifacts/res-eval/code/fb-57f5"
        runner = ev.slurm_runner_script(t, "/x", f"{repo}/scripts/a.py", [], "/c", pythonpath=[repo])
        line = f'export PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}"{repo}'
        self.assertIn(line, runner)
        self.assertLess(runner.index("source /x/env"), runner.index(line), "after the env, so it adds to it")
        self.assertNotIn("PYTHONPATH", ev.slurm_runner_script(t, "/x", "/s.py", [], "/c"))

    def test_a_multi_gpu_runner_pins_every_card_and_launches_one_rank_per_card(self) -> None:
        t = ev.Target("horizon", "slurm", "c125-013", 0, "u@login", "/w", "/w/artifacts", job="71017", uuid="GPU-a")
        t.extra_uuids = ("GPU-b", "GPU-c", "GPU-d")
        runner = ev.slurm_runner_script(t, "/x", "/workspace/ext/r/train.py", [], "/c", python="/r/venv/bin/python")
        self.assertIn("export CUDA_VISIBLE_DEVICES=GPU-a,GPU-b,GPU-c,GPU-d RES_EVAL_DEVICE=cuda:0", runner)
        launch = re.search(
            r"-m torch.distributed.run --standalone --nproc_per_node=4 --no-python bash -c ('.*?') rank", runner
        )
        self.assertIsNotNone(launch, runner)
        self.assertIn("rank /r/venv/bin/python /workspace/ext/r/train.py", runner)
        pin = shlex.split(launch.group(1))[0]
        mine = sorted(os.sched_getaffinity(0))
        share = len(mine) // 4
        if share:  # each rank on its own quarter of the step's CPUs
            cpus = " ".join(map(str, mine[: 4 * share]))
            for rank in range(4):
                env = {"RES_CPUS": cpus, "LOCAL_WORLD_SIZE": "4", "LOCAL_RANK": str(rank), "PATH": "/usr/bin:/bin"}
                show = 'echo "$OMP_NUM_THREADS $(nproc)"'
                out = subprocess.run(
                    ["bash", "-c", pin, "rank", "bash", "-c", show], env=env, capture_output=True, text=True
                )
                self.assertEqual(out.stdout.split()[0], str(share), f"OMP_NUM_THREADS is the rank's share: {out}")
                if shutil.which("taskset"):
                    self.assertEqual(out.stdout.split()[1], str(share), f"the rank runs on its share only: {out}")
        stage = ev.Stage(t)
        stage.dir, stage.tree = "/w/artifacts/res-eval/x", "t"
        self.assertIn("--cards 4", " ".join(stage._exec_cmd([])[0]), "the step asks for all four cards' CPUs")
        for u in t.uuids:
            self.assertIn(f"nvidia-smi -i {u} > /dev/null", runner, "each card is checked visible")
        self.assertIn("nvidia-smi -i GPU-a,GPU-b,GPU-c,GPU-d --query-compute-apps", runner, "and all drain")
        self.assertIn(
            'export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}$gomp"', runner, "libgomp first on aarch64 (Isaac Sim)"
        )
        self.assertEqual(subprocess.run(["bash", "-n"], input=runner, text=True).returncode, 0)
        one = ev.Target("horizon", "slurm", "c125-013", 0, "u@login", "/w", "/w/artifacts", job="71017", uuid="GPU-a")
        self.assertNotIn("torch.distributed.run", ev.slurm_runner_script(one, "/x", "/s.py", [], "/c"))

    def test_gpus_takes_a_named_node(self) -> None:
        for argv in (["--any"], ["--lease", "abc"]):
            with self.subTest(argv=argv):
                args = ev.parse_args([__file__, "--holder", "h", "--gpus", "4", *argv])
                with self.assertRaises(SystemExit) as ctx:
                    ev.cmd_eval(args, [], mock.Mock())
                self.assertIn("--gpus N takes --on <node>", str(ctx.exception.code))

    def test_gpus_adds_distributed_for_a_script_that_defines_it(self) -> None:
        """`--gpus N` without `--distributed` would build every rank on cuda:0; a script that takes it gets it."""
        with tempfile.TemporaryDirectory() as tmp:
            takes, plain = Path(tmp) / "train.py", Path(tmp) / "eval.py"
            takes.write_text('parser.add_argument(\n    "--distributed",\n    action="store_true",\n)\n')
            plain.write_text("print('one process')\n")
            for script, gpus, extra, added in ((takes, "4", [], True), (takes, "1", [], False),
                                               (takes, "4", ["--distributed"], False), (plain, "4", [], False)):  # fmt: skip
                with self.subTest(script=script.name, gpus=gpus, extra=extra):
                    args = ev.parse_args([
                        str(script),
                        "--holder",
                        "h",
                        "--on",
                        "c125-013",
                        "--gpus",
                        gpus,
                        "--",
                        *extra,
                    ])
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                        ev.cmd_eval(args, [], mock.Mock())  # no pools: it stops at the claim
                    self.assertEqual("adding --distributed" in err.getvalue(), added, err.getvalue())

    def test_gpus_takes_a_positive_count(self) -> None:
        for n in ("0", "-2"):
            with self.subTest(n=n):
                args = ev.parse_args([__file__, "--holder", "h", "--on", "c125-013", "--gpus", n])
                with self.assertRaises(SystemExit) as ctx:
                    ev.cmd_eval(args, [], mock.Mock())
                self.assertIn("card count of 1 or more", str(ctx.exception.code))

    def test_runner_pins_by_uuid_and_stops_on_request(self) -> None:
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", "/w", "/w/artifacts", job="35", uuid="GPU-ab")
        runner = ev.slurm_runner_script(t, "/workspace/artifacts/res-eval/x", "/workspace/ext/r/s.py", ["A"], "/c")
        self.assertIn("nvidia-smi -i GPU-ab", runner)
        self.assertIn("export CUDA_VISIBLE_DEVICES=GPU-ab RES_EVAL_DEVICE=cuda:0", runner)
        self.assertIn("/isaac-sim/python.sh /workspace/ext/r/s.py", runner)
        self.assertIn("/workspace/artifacts/res-eval/x/stop", runner)
        self.assertIn("> /workspace/artifacts/res-eval/x/status", runner)
        rooted = ev.slurm_runner_script(t, "/x", "/workspace/ext/r/s.py", [], "/c", python="/r/venv/bin/python")
        self.assertIn("/r/venv/bin/python /workspace/ext/r/s.py", rooted, "--root runs the root's python")

    def test_a_named_tree_is_checked_complete_and_touched(self) -> None:
        t = ev.Target("horizon", "slurm", "c101-035", 1, "u@login", "/w", "/w/artifacts", job="57902", uuid="GPU-ab")
        with mock.patch.object(ev, "profile_value", return_value=""), \
                mock.patch.object(ev.subprocess, "run", return_value=mock.Mock(returncode=0, stderr="")) as run:  # fmt: skip
            self.assertIn("legacy-96a4393458", ev.use_tree(t, "legacy-96a4393458")[0])
        remote = run.call_args.args[0][-1]
        self.assertIn("[ -f /w/trees/legacy-96a4393458/.complete ] && touch /w/trees/legacy-96a4393458", remote)
        for rc, msg in ((1, "no complete tree"), (255, "could not reach")):
            with mock.patch.object(ev, "profile_value", return_value=""), \
                    mock.patch.object(ev.subprocess, "run", return_value=mock.Mock(returncode=rc, stderr="x")), \
                    self.assertRaisesRegex(SystemExit, msg):  # fmt: skip
                ev.use_tree(t, "legacy-96a4393458")
        with self.assertRaises(SystemExit):
            ev.use_tree(t, "../etc")

    def test_a_tree_script_is_found_under_its_repos_old_or_new_name(self) -> None:
        t = ev.Target("horizon", "slurm", "c101-035", 1, "u@login", "/w", "/w/artifacts", job="57902", uuid="GPU-ab")
        found = mock.Mock(returncode=0, stdout="hhlm_tasks\n", stderr="")
        with mock.patch.object(ev, "profile_value", return_value=""), \
                mock.patch.object(ev.subprocess, "run", return_value=found) as run, \
                contextlib.redirect_stderr(io.StringIO()):  # fmt: skip
            self.assertEqual(ev.use_tree(t, "old", "fbexplore_tasks", "s.py")[1], "hhlm_tasks")
        remote = run.call_args.args[0][-1]
        self.assertTrue(remote.startswith("sh -c "), remote)
        self.assertIn("/w/trees/old/fbexplore_tasks/s.py", remote)
        self.assertIn("/w/trees/old/hhlm_tasks/s.py", remote)
        with mock.patch.object(ev, "profile_value", return_value=""), \
                mock.patch.object(ev.subprocess, "run", return_value=mock.Mock(returncode=4, stdout="", stderr="")), \
                self.assertRaisesRegex(SystemExit, "no fbexplore_tasks/s.py"):  # fmt: skip
            ev.use_tree(t, "old", "fbexplore_tasks", "s.py")

    def test_a_staged_tree_id_is_read_from_develop_stage(self) -> None:
        out = "  robot_rl /p abc worktree 123\nRun with: pls run --on amd-rtx --tree res-eval-0123456789 -- <script>\n"
        done = mock.Mock(returncode=0, stdout=out)
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", "/w", "/w/artifacts", job="35", uuid="GPU-ab")
        with (
            mock.patch.object(ev.subprocess, "run", return_value=done) as run,
            mock.patch.object(ev, "profile_value", return_value=""),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            tree = ev.stage_tree(t, {"robot_rl": "/p", "hcrl_robots": "/q", "IsaacLab": "/i"})
        self.assertEqual(tree, "res-eval-0123456789")
        [stage_call] = [c for c in run.call_args_list if c.args[0][2:3] == ["stage"]]
        self.assertEqual(stage_call.args[0][2:], ["stage", "res-eval", "robot_rl=/p"], "asset repos stay shared")
        self.assertEqual(stage_call.kwargs["env"]["CLUSTER"], "amd-rtx")
        check, prune = (c.args[0][-1] for c in run.call_args_list[-2:])
        self.assertTrue(
            check.startswith("[ -d /w/trees/res-eval-0123456789 ] && touch /w/trees/res-eval-0123456789;"),
            "a reused tree counts as just used, and a pruned one is never recreated as a file",
        )
        self.assertTrue(check.endswith("[ -f /w/trees/res-eval-0123456789/.complete ]"), "the tree must still exist")
        self.assertNotIn("rm -rf", check, "the run never waits on a prune")
        self.assertIn("/w/trees/res-eval-*", prune)
        self.assertIn("res-eval-0123456789", prune, "the tree just staged is never pruned")
        self.assertIn(".in-use", prune, "a tree a running step uses is never pruned")
        self.assertTrue(prune.startswith("nohup setsid flock -n /w/trees/.prune.lock "), "detached, one at a time")
        self.assertTrue(prune.endswith(">> /w/trees/.prune.log 2>&1 < /dev/null &"))

    def test_a_wt_asset_worktree_is_staged_in_the_tree(self) -> None:
        """A --wt set's *_robots worktree ships in the code tree, over the cluster's shared copy."""
        out = "Run with: pls run --on amd-rtx --tree res-eval-0123456789 -- <script>\n"
        done = mock.Mock(returncode=0, stdout=out)
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", "/w", "/w/artifacts", job="35", uuid="GPU-ab")
        with (
            mock.patch.object(ev.subprocess, "run", return_value=done) as run,
            mock.patch.object(ev, "profile_value", return_value=""),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            ev.stage_tree(t, {"robot_rl": "/p", "hcrl_robots": "/q"}, {"hcrl_robots": "/wt"})
        [stage_call] = [c for c in run.call_args_list if c.args[0][2:3] == ["stage"]]
        self.assertEqual(stage_call.args[0][2:], ["stage", "res-eval", "robot_rl=/p", "hcrl_robots=/wt"])

    def test_a_reused_tree_pruned_before_the_run_is_staged_again(self) -> None:
        out = "Run with: pls run --on amd-rtx --tree res-eval-0123456789 -- <script>\n"
        staged = mock.Mock(returncode=0, stdout=out)
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", "/w", "/w/artifacts", job="35", uuid="GPU-ab")

        def runs(*prunes: int) -> Callable[..., mock.Mock]:  # stages report the tree; prune checks return the next code
            left = list(prunes)
            return (
                lambda cmd, **kw: mock.Mock(returncode=left.pop(0) if left else 0, stderr="timeout")
                if os.path.basename(cmd[0]) in ("ssh", "ssh_slot.sh")
                else staged
            )

        with (
            mock.patch.object(ev.subprocess, "run", side_effect=runs(1, 0)) as run,
            mock.patch.object(ev, "profile_value", return_value=""),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(ev.stage_tree(t, {"robot_rl": "/p"}), "res-eval-0123456789")
        self.assertEqual(sum(c.args[0][2:3] == ["stage"] for c in run.call_args_list), 2)
        with (
            mock.patch.object(ev.subprocess, "run", side_effect=runs(1, 1)),
            mock.patch.object(ev, "profile_value", return_value=""),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            ev.stage_tree(t, {"robot_rl": "/p"})
        with (  # an ssh failure leaves the tree's state unknown: no restage, and the exit says so
            mock.patch.object(ev.subprocess, "run", side_effect=runs(255)) as run,
            mock.patch.object(ev, "profile_value", return_value=""),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(SystemExit, "could not reach amd-rtx"),
        ):
            ev.stage_tree(t, {"robot_rl": "/p"})
        self.assertEqual(sum(c.args[0][2:3] == ["stage"] for c in run.call_args_list), 1)


class LocalDataInPlaceTest(unittest.TestCase):
    """A local run reads data repos from resources/ in place: a --wt data worktree must match that copy."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.main = self.tmp / "resources" / "ssti_robots"
        _git_repo(self.main)
        self.wt = self.main / "worktrees" / "wt"
        subprocess.run(["git", "-C", str(self.main), "worktree", "add", "-q", str(self.wt)], check=True)

    def _check(self) -> dict:
        with contextlib.redirect_stderr(io.StringIO()):
            return ev.local_data_in_place({"ssti_robots": str(self.wt)}, str(self.tmp))

    def test_a_worktree_at_the_shared_commit_reads_in_place(self) -> None:
        self.assertEqual(self._check(), {}, "nothing to ship")

    def test_a_worktree_on_another_commit_is_refused(self) -> None:
        (self.wt / "mod.py").write_text("x = 2\n")
        subprocess.run(["git", "-C", str(self.wt), "commit", "-qam", "urdf"], check=True)
        with self.assertRaises(SystemExit) as cm:
            self._check()
        self.assertIn("ssti_robots (worktree", str(cm.exception.code))

    def test_a_squash_merge_of_the_worktrees_branch_counts_as_the_same(self) -> None:
        """Different commits with the same content: resources/ holds the squash of the worktree's branch."""
        for repo in (self.wt, self.main):
            (repo / "mod.py").write_text("x = 2\n")
            subprocess.run(["git", "-C", str(repo), "commit", "-qam", f"urdf in {repo.name}"], check=True)
        self.assertEqual(self._check(), {})

    def test_uncommitted_edits_in_resources_are_refused(self) -> None:
        (self.main / "mod.py").write_text("x = 4\n")
        with self.assertRaises(SystemExit) as cm:
            self._check()
        self.assertIn("resources/ at", str(cm.exception.code))
        self.assertIn("dirty", str(cm.exception.code))

    def test_uncommitted_edits_in_the_worktree_are_refused(self) -> None:
        (self.wt / "mod.py").write_text("x = 3\n")
        with self.assertRaises(SystemExit) as cm:
            self._check()
        self.assertIn("dirty", str(cm.exception.code))


class LocalCodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        for repo in ("hcrl_isaaclab", "robot_rl", "ssti_tasks", "ssti_robots"):
            (self.tmp / "resources" / repo).mkdir(parents=True)
        (self.tmp / "resources" / "ssti_tasks" / "worktrees" / "wt").mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def test_packages_only_with_worktree_overrides(self) -> None:
        code = ev.local_code(str(self.tmp), "wt")
        self.assertEqual(sorted(code), ["hcrl_isaaclab", "robot_rl", "ssti_tasks"])
        self.assertTrue(code["ssti_tasks"].endswith("ssti_tasks/worktrees/wt"))
        self.assertTrue(code["robot_rl"].endswith("resources/robot_rl"))

    def test_hcrl_sim2real_ships_and_its_worktree_alone_is_a_set(self) -> None:
        (self.tmp / "resources" / "hcrl_sim2real" / "worktrees" / "mjx").mkdir(parents=True)
        code = ev.local_code(str(self.tmp), "mjx")
        self.assertTrue(code["hcrl_sim2real"].endswith("hcrl_sim2real/worktrees/mjx"))
        self.assertTrue(code["ssti_tasks"].endswith("resources/ssti_tasks"))
        self.assertTrue(ev.local_code(str(self.tmp), "")["hcrl_sim2real"].endswith("resources/hcrl_sim2real"))

    def test_the_deploy_repo_ships_with_its_worktree_in_the_set(self) -> None:
        self.assertNotIn("booster-deploy", ev.local_code(str(self.tmp), "wt"), "only once the workspace has it")
        (self.tmp / "resources" / "booster-deploy" / "worktrees" / "wt").mkdir(parents=True)
        self.assertTrue(ev.local_code(str(self.tmp), "wt")["booster-deploy"].endswith("booster-deploy/worktrees/wt"))
        self.assertTrue(ev.local_code(str(self.tmp), "")["booster-deploy"].endswith("resources/booster-deploy"))

    def test_a_holosoma_worktree_joins_the_set(self) -> None:
        (self.tmp / "resources" / "holosoma" / "worktrees" / "wt").mkdir(parents=True)
        code = ev.local_code(str(self.tmp), "wt")
        self.assertTrue(code["holosoma"].endswith("holosoma/worktrees/wt"))
        (self.tmp / "resources" / "holosoma" / "worktrees" / "solo").mkdir()
        self.assertTrue(ev.local_code(str(self.tmp), "solo")["holosoma"].endswith("holosoma/worktrees/solo"))

    def test_a_retargeting_or_vlm_worktree_joins_the_set(self) -> None:
        for repo in ("hcrl_retargeting", "hcrl_vlm"):
            (self.tmp / "resources" / repo / "worktrees" / "wt").mkdir(parents=True)
            self.assertTrue(ev.local_code(str(self.tmp), "wt")[repo].endswith(f"{repo}/worktrees/wt"))
            self.assertNotIn(repo, ev.local_code(str(self.tmp), ""), "a main checkout never ships")

    def test_a_worktree_the_run_does_not_ship_is_named(self) -> None:
        for repo in ("IsaacLab", "motion_datasets"):
            (self.tmp / "resources" / repo / "worktrees" / "wt").mkdir(parents=True)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            ev.local_code(str(self.tmp), "wt")
        self.assertIn("IsaacLab is not in this run's worktree set", err.getvalue())
        self.assertNotIn("motion_datasets", err.getvalue(), "it ships as data")

    def test_a_set_without_a_holosoma_worktree_is_unchanged(self) -> None:
        """holosoma's main checkout is never shipped: without its worktree the target's own install is imported."""
        (self.tmp / "resources" / "holosoma" / "worktrees" / "other").mkdir(parents=True)
        self.assertEqual(sorted(ev.local_code(str(self.tmp), "wt")), ["hcrl_isaaclab", "robot_rl", "ssti_tasks"])
        self.assertNotIn("holosoma", ev.local_code(str(self.tmp), ""))

    def test_unknown_worktree_set_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            ev.local_code(str(self.tmp), "nope")

    def test_a_set_of_data_worktrees_only_is_a_valid_set(self) -> None:
        (self.tmp / "resources" / "motion_datasets" / "worktrees" / "bundle").mkdir(parents=True)
        (self.tmp / "resources" / "ssti_robots" / "worktrees" / "bundle").mkdir(parents=True)
        code = ev.local_code(str(self.tmp), "bundle")
        self.assertTrue(code["robot_rl"].endswith("resources/robot_rl"), "packages come from the main checkouts")
        data = ev.local_data(str(self.tmp), "bundle")
        self.assertEqual(sorted(data), ["motion_datasets", "ssti_robots"])
        self.assertTrue(data["motion_datasets"].endswith("motion_datasets/worktrees/bundle"))
        self.assertEqual(ev.local_data(str(self.tmp), ""), {})


class SshStageTest(Isolated):
    """The ssh code path against a stub ssh: snapshots, links and the shared checkout are real directories."""

    def setUp(self) -> None:
        super().setUp()
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "ssh").write_text(SSH_STUB)
        (bin_dir / "ssh").chmod(0o755)
        self.patches.append(mock.patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"}))
        self.patches[-1].start()
        self.ws = self.tmp / "remote_ws"
        for repo in ("robot_rl", "hcrl_robots"):
            (self.ws / "resources" / repo).mkdir(parents=True)
        self.shared_file = self.ws / "resources" / "robot_rl" / "mod.py"
        self.shared_file.write_text("shared = True\n")
        self.src = self.tmp / "local" / "robot_rl"
        _git_repo(self.src)
        pool = Pool("larg", "ssh", {"user": "u", "workspace": str(self.ws), "scratch": str(self.tmp / "scratch")})
        self.t = ev.make_target(pool, "box", 0)
        self.local_ws = self.tmp / "local_assets_ws"
        (self.local_ws / "resources" / "hcrl_robots").mkdir(parents=True)
        self.patches.append(mock.patch.object(ev, "local_workspace", return_value=str(self.local_ws)))
        self.patches[-1].start()

    def _stage(self) -> ev.Stage:
        stage = ev.Stage(self.t)
        stage.make()
        with contextlib.redirect_stderr(io.StringIO()):
            stage.pp, stage.manifest = stage.sync_code({"robot_rl": str(self.src)})
        return stage

    def test_an_asset_repo_that_is_a_package_is_imported_from_the_boxs_copy(self) -> None:
        """ssti_robots imports as a package; a box whose venv never installed it must still find it."""
        for ws in (self.local_ws, self.ws):
            (ws / "resources" / "ssti_robots").mkdir(parents=True)
            (ws / "resources" / "ssti_robots" / "pyproject.toml").write_text("[project]\nname = 'ssti_robots'\n")
        stage = self._stage()
        self.assertEqual(stage.pp, [f"{stage.dir}/resources/robot_rl", f"{stage.dir}/resources/ssti_robots"])
        self.assertEqual(os.path.realpath(f"{stage.dir}/resources/ssti_robots"), str(self.ws / "resources/ssti_robots"))
        self.assertNotIn(f"{stage.dir}/resources/hcrl_robots", stage.pp, "a pure asset repo stays off PYTHONPATH")

    def test_code_lands_in_a_snapshot_never_in_the_shared_checkout(self) -> None:
        stage = self._stage()
        self.assertEqual(self.shared_file.read_text(), "shared = True\n")
        snap = Path(os.path.realpath(f"{stage.dir}/resources/robot_rl"))
        self.assertTrue(snap.name.startswith("robot_rl-") and (snap / ".complete").is_file())
        self.assertEqual((snap / "mod.py").read_text(), "x = 1\n")
        self.assertEqual(stage.pp, [f"{stage.dir}/resources/robot_rl"])
        self.assertEqual(os.path.realpath(f"{stage.dir}/resources/hcrl_robots"), str(self.ws / "resources/hcrl_robots"))

    def test_a_full_ssh_box_starts_a_prune_and_refuses(self) -> None:
        pool = Pool("larg", "ssh", {"min_free_disk_gb": 10**9})
        with self.assertRaises(SystemExit) as cm:
            ev.check_free_disk(self.t, pool)
        self.assertIn("nothing staged", str(cm.exception.code))
        ev.prune_ssh_runs.assert_called_once_with(self.t, force=True)

    def test_reusing_a_snapshot_marks_it_used(self) -> None:
        mark = Path(os.path.realpath(f"{self._stage().dir}/resources/robot_rl")) / ".complete"
        os.utime(mark, (1, 1))
        self._stage()
        self.assertGreater(mark.stat().st_mtime, time.time() - 60)

    def _data(self) -> Path:
        data = self.tmp / "local" / "motion_datasets_wt"
        _git_repo(data)
        (data / "lafan1").mkdir()
        (data / "lafan1" / "bundle.pt").write_bytes(b"\x80" * 4096)
        subprocess.run(["git", "-C", str(data), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(data), "commit", "-qm", "bundle"], check=True)
        return data

    def test_a_data_worktree_ships_as_a_snapshot_on_no_pythonpath(self) -> None:
        data = self._data()
        stage = ev.Stage(self.t)
        stage.make()
        with contextlib.redirect_stderr(io.StringIO()):
            pp, manifest = stage.sync_code({"robot_rl": str(self.src)}, {"motion_datasets": str(data)})
        snap = Path(os.path.realpath(f"{stage.dir}/resources/motion_datasets"))
        self.assertTrue(snap.name.startswith("motion_datasets-") and (snap / "lafan1" / "bundle.pt").is_file())
        self.assertEqual(pp, [f"{stage.dir}/resources/robot_rl"], "data is linked, never imported")
        self.assertTrue(manifest[-1].endswith("(data)"))
        self.assertFalse((self.ws / "resources" / "motion_datasets").exists(), "nothing created in the box workspace")
        self.assertFalse((snap / "logs").exists(), "no run-output links in a data snapshot")

    def test_a_root_install_fills_in_repos_the_box_workspace_lacks(self) -> None:
        """A box workspace without motion_datasets still resolves it, from the --root install's copy."""
        root = self.tmp / "isaac3"
        for repo in ("motion_datasets", "hcrl_robots", "hcrl_retargeting"):
            (root / "resources" / repo).mkdir(parents=True)
            (root / "resources" / repo / "README.md").write_text("")
        (self.ws / "resources" / "hcrl_retargeting" / "logs").mkdir(parents=True)  # an earlier run's output dirs
        stage = ev.Stage(self.t)
        stage.make()
        with contextlib.redirect_stderr(io.StringIO()):
            stage.sync_code({"robot_rl": str(self.src)}, root=str(root))
        res = f"{stage.dir}/resources"
        for repo in ("motion_datasets", "hcrl_retargeting"):
            self.assertEqual(os.path.realpath(f"{res}/{repo}"), str(root / "resources" / repo))
        self.assertEqual(
            os.path.realpath(f"{res}/hcrl_robots"), str(self.ws / "resources/hcrl_robots"), "the workspace's copy wins"
        )
        bare = ev.Stage(self.t)
        bare.make()
        with contextlib.redirect_stderr(io.StringIO()):
            bare.sync_code({"robot_rl": str(self.src)})
        self.assertFalse(os.path.exists(f"{bare.dir}/resources/motion_datasets"), "no --root, no fallback")

    def test_an_asset_repo_ships_at_the_main_checkouts_head_over_the_boxs_stale_copy(self) -> None:
        """A set without an ssti_robots worktree runs the launching checkout's HEAD, not the box's older copy."""
        local = self.local_ws / "resources" / "ssti_robots"
        _git_repo(local)
        (local / "mod.py").write_text("x = 'uncommitted'\n")
        (self.ws / "resources" / "ssti_robots").mkdir(parents=True)
        (self.ws / "resources" / "ssti_robots" / "mod.py").write_text("x = 'stale'\n")
        stage = self._stage()
        shipped = Path(stage.dir) / "resources" / "ssti_robots"
        self.assertEqual((shipped / "mod.py").read_text(), "x = 1\n", "HEAD, without the checkout's own edits")
        self.assertIn("ssti_robots", stage.refs)
        self.assertTrue(any("ssti_robots" in m and "main checkout HEAD" in m for m in stage.manifest))
        again = self._stage()
        self.assertEqual(
            os.path.realpath(Path(again.dir) / "resources/ssti_robots"), os.path.realpath(shipped), "snapshot reused"
        )
        self.assertEqual(os.path.realpath(f"{stage.dir}/resources/hcrl_robots"), str(self.ws / "resources/hcrl_robots"))

    def test_a_holosoma_worktree_ships_and_imports_from_its_src_package(self) -> None:
        """holosoma's package is <repo>/src/holosoma_retargeting: that, not the repo root, goes on PYTHONPATH."""
        holo = self.tmp / "local" / "holosoma_wt"
        _git_repo(holo)
        pkg = holo / "src" / "holosoma_retargeting" / "holosoma_retargeting"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        subprocess.run(["git", "-C", str(holo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(holo), "commit", "-qm", "pkg"], check=True)
        stage = ev.Stage(self.t)
        stage.make()
        with contextlib.redirect_stderr(io.StringIO()):
            pp, manifest = stage.sync_code({"robot_rl": str(self.src), "holosoma": str(holo)})
        res = f"{stage.dir}/resources"
        self.assertEqual(pp, [f"{res}/robot_rl", f"{res}/holosoma/src/holosoma_retargeting"])
        snap = Path(os.path.realpath(f"{res}/holosoma"))
        self.assertTrue(snap.name.startswith("holosoma-") and (snap / ".complete").is_file())
        self.assertTrue(any(line.startswith(f"holosoma {holo} ") and f"-> {snap}" in line for line in manifest))
        self.assertIn("holosoma", stage.refs, "pls_refs records its commit")
        imported = subprocess.run(
            [sys.executable, "-c", "import holosoma_retargeting as h; print(h.__file__)"],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": ":".join(pp)},
            cwd=self.tmp,
        )
        self.assertEqual(
            imported.stdout.strip(), f"{res}/holosoma/src/holosoma_retargeting/holosoma_retargeting/__init__.py"
        )

    def test_a_data_worktree_with_lfs_pointers_is_refused(self) -> None:
        data = self._data()
        (data / "lafan1" / "walk.pt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:ab\nsize 9\n")
        stage = ev.Stage(self.t)
        stage.make()
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(io.StringIO()):
            stage.sync_code({"robot_rl": str(self.src)}, {"motion_datasets": str(data)})
        self.assertIn("git-lfs pointer", str(ctx.exception.code))
        self.assertIn("lafan1/walk.pt", str(ctx.exception.code))

    def test_a_repo_first_linked_then_shipped_never_writes_through_the_link(self) -> None:
        stage = self._stage()
        self.assertTrue(os.path.islink(f"{stage.dir}/resources/robot_rl"))
        (self.src / "mod.py").write_text("x = 2\n")
        self._stage()
        self.assertEqual(self.shared_file.read_text(), "shared = True\n")

    def test_a_deleted_file_is_not_importable_after_the_next_snapshot(self) -> None:
        first = self._stage()
        (self.src / "old_mod.py").unlink()
        second = self._stage()
        a, b = (os.path.realpath(f"{s.dir}/resources/robot_rl") for s in (first, second))
        self.assertNotEqual(a, b)
        self.assertTrue(os.path.exists(f"{a}/old_mod.py"))
        self.assertFalse(os.path.exists(f"{b}/old_mod.py"))
        self.assertIn("dirty=1", second.manifest[0])

    def test_concurrent_stages_share_one_complete_snapshot(self) -> None:
        stages = [ev.Stage(self.t) for _ in range(3)]
        for s in stages:
            s.make()

        def sync(s: ev.Stage) -> None:
            with contextlib.redirect_stderr(io.StringIO()):
                s.sync_code({"robot_rl": str(self.src)})

        threads = [threading.Thread(target=sync, args=(s,)) for s in stages]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        snaps = {os.path.realpath(f"{s.dir}/resources/robot_rl") for s in stages}
        self.assertEqual(len(snaps), 1)
        self.assertEqual(list((self.tmp / "scratch" / "res-eval" / "code").glob("*.partial.*")), [])
        self.assertEqual(len({s.dir for s in stages}), 3)

    def test_a_mode_change_on_a_changed_file_is_a_new_fingerprint(self) -> None:
        (self.src / "new.py").write_text("z = 1\n")
        before = ev.code_fingerprint(str(self.src))[0]
        (self.src / "new.py").chmod(0o755)
        self.assertNotEqual(ev.code_fingerprint(str(self.src))[0], before)

    def test_a_staged_rename_counts_once(self) -> None:
        subprocess.run(["git", "-C", str(self.src), "mv", "mod.py", "renamed.py"], check=True)
        self.assertTrue(ev.code_fingerprint(str(self.src))[1].endswith("dirty=1"))

    def test_snapshots_are_read_only(self) -> None:
        stage = self._stage()
        snap = Path(os.path.realpath(f"{stage.dir}/resources/robot_rl"))
        self.assertFalse(os.access(snap / "mod.py", os.W_OK))
        self.assertFalse(os.access(snap, os.W_OK))

    def test_run_output_inside_a_snapshot_lands_in_the_workspace(self) -> None:
        """A script that writes <repo>/logs (video_logger's checkpoints and videos) writes the box workspace's copy."""
        stage = self._stage()
        snap = Path(os.path.realpath(f"{stage.dir}/resources/robot_rl"))
        for d in ev.SNAPSHOT_RW_DIRS:
            self.assertEqual(os.path.realpath(snap / d), str(self.ws / "resources" / "robot_rl" / d))
        (snap / "logs" / "video_logger").mkdir()
        (snap / "logs" / "video_logger" / "model_10.pt").write_text("w")
        self.assertTrue((self.ws / "resources/robot_rl/logs/video_logger/model_10.pt").is_file())
        self.assertFalse(os.access(snap, os.W_OK), "the snapshot itself stays read-only")

    def test_a_snapshot_from_before_the_output_links_gets_them_on_reuse(self) -> None:
        snap = Path(os.path.realpath(f"{self._stage().dir}/resources/robot_rl"))
        snap.chmod(0o755)
        for d in ev.SNAPSHOT_RW_DIRS:
            (snap / d).unlink()
        snap.chmod(0o555)
        again = Path(os.path.realpath(f"{self._stage().dir}/resources/robot_rl"))
        self.assertEqual(again, snap)
        self.assertTrue(all((snap / d).is_symlink() for d in ev.SNAPSHOT_RW_DIRS))
        self.assertFalse(os.access(snap, os.W_OK))

    def test_a_main_checkout_repo_ships_at_its_head_commit(self) -> None:
        """Without a worktree, a repo ships as the main checkout's HEAD: none of the checkout's uncommitted edits, and
        never the box's own copy, which can be stale."""
        local_ws = self.tmp / "local_ws"
        (local_ws / "resources").mkdir(parents=True)
        (local_ws / "resources" / "robot_rl").symlink_to(self.src)
        (self.src / "mod.py").write_text("x = 'uncommitted'\n")
        (self.src / "scratch_notes.py").write_text("z = 1\n")
        with mock.patch.object(ev, "local_workspace", return_value=str(local_ws)):
            stage = self._stage()
        snap = Path(os.path.realpath(f"{stage.dir}/resources/robot_rl"))
        self.assertTrue(snap.name.startswith("robot_rl-"), "a snapshot, not the box's workspace copy")
        self.assertEqual((snap / "mod.py").read_text(), "x = 1\n")
        self.assertFalse((snap / "scratch_notes.py").exists())
        self.assertIn("main checkout", stage.manifest[0])
        self.assertEqual(self.shared_file.read_text(), "shared = True\n")
        worktrees = subprocess.run(["git", "-C", str(self.src), "worktree", "list"], capture_output=True, text=True)
        self.assertEqual(len(worktrees.stdout.strip().splitlines()), 1, "the temporary HEAD checkout is removed")

    def test_an_interrupted_upload_leaves_no_partial(self) -> None:
        stage = ev.Stage(self.t)
        stage.make()
        real = subprocess.run

        def interrupt_rsync(cmd: list, **kw: object) -> subprocess.CompletedProcess:
            if cmd[:1] == ["rsync"]:
                raise KeyboardInterrupt
            return real(cmd, **kw)

        with (
            mock.patch.object(ev.subprocess, "run", side_effect=interrupt_rsync),
            self.assertRaises(KeyboardInterrupt),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            stage.sync_code({"robot_rl": str(self.src)})
        self.assertEqual(list((self.tmp / "scratch" / "res-eval" / "code").glob("*.partial.*")), [])

    def test_the_env_file_is_never_readable_by_others(self) -> None:
        stage = self._stage()
        modes = []
        real_put = ev.Stage.put

        def spy(self_: ev.Stage, src: str, rel: str, mode: int = 0o600) -> str:
            modes.append(os.stat(src).st_mode & 0o777)
            return real_put(self_, src, rel, mode)

        with mock.patch.object(ev.Stage, "put", spy):
            dest = stage.write("WANDB_API_KEY=x\n", "env")
        self.assertEqual(modes, [0o600])
        self.assertEqual(os.stat(dest).st_mode & 0o777, 0o600)

    def test_staging_never_deletes(self) -> None:
        with mock.patch.object(ev.subprocess, "run", wraps=subprocess.run) as run:
            stage = self._stage()
            stage.put(__file__, "x.py")
        self.assertFalse(any("--delete" in " ".join(map(str, c.args[0])) for c in run.call_args_list))

    def test_a_symlinked_checkpoint_lands_as_its_content(self) -> None:
        real = self.tmp / "real.pt"
        real.write_text("weights")
        link = self.tmp / "link.pt"
        link.symlink_to(real)
        stage = self._stage()
        dest = stage.link_checkpoint(str(link), "A")
        self.assertEqual(Path(dest).read_text(), "weights")
        self.assertFalse(os.path.islink(dest))


CLUSTER_DEV_STUB = """#!/usr/bin/env bash
# records its call, then runs the command after -- here: in the background with --detach, else in the foreground
{ echo "JOB=${DEV_JOBID:-} CLUSTER=${CLUSTER:-}"; printf '%s\\n' "$@"; } > "$CALLS"
[ -n "${FAIL_START:-}" ] && exit 1
detach=""; log=/dev/null
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    case "$1" in --detach) detach=1 ;; --log) log="$2"; shift ;; esac
    shift
done
shift
[ -n "$detach" ] && { setsid nohup "$@" > "$log" 2>&1 < /dev/null & exit 0; }
exec "$@"
"""

# the card a step can see is GPU-ab; no process is left on it after a run
NVIDIA_SMI_STUB = """#!/usr/bin/env bash
case " $* " in *" --query-compute-apps"*) exit 0 ;; esac
[ "$2" = GPU-ab ]
"""

SLURM_SCRIPT = """import os, sys, time
for k in ("CUDA_VISIBLE_DEVICES", "RES_EVAL_DEVICE", "TMPDIR", "N"):
    print(k, os.environ.get(k, "-"))
print("CWD", os.getcwd())
print("DEFAULTS", open("config-defaults.yaml").read() if os.path.exists("config-defaults.yaml") else "-")
print("PID", os.getpid(), flush=True)
if os.environ.get("CKPT_A"):
    print("CKPT_A_CONTENT", open(os.environ["CKPT_A"]).read())
mode = os.environ.get("MODE", "")
if mode == "traceback":
    print("Traceback (most recent call last):")
if mode == "hang":
    time.sleep(120)
"""


class SlurmEvalTest(Isolated):
    """A run on a held sentinel's card, executed here: stub ssh (the login is this machine), stub cluster_dev.sh,
    stub nvidia-smi, and container paths equal to the stage's own."""

    def setUp(self) -> None:
        super().setUp()
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        for name, text in (("ssh", SSH_STUB), ("nvidia-smi", NVIDIA_SMI_STUB), ("squeue", "#!/bin/sh\necho amd-rtx\n")):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        stub = self.tmp / "cluster_dev.sh"
        stub.write_text(CLUSTER_DEV_STUB)
        self.calls = self.tmp / "calls"
        self.remote = self.tmp / "cluster"
        ws = self.tmp / "ws"
        self.main_repo = ws / "resources" / "hcrl_isaaclab"
        self.main_repo.mkdir(parents=True)
        self.src = self.tmp / "local" / "robot_rl" / "worktrees" / "wt"
        _git_repo(self.src)
        self.code = {"robot_rl": str(self.src), "hcrl_isaaclab": str(self.main_repo)}
        self.env_patch = mock.patch.dict(
            os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(self.calls)}
        )
        for p in (
            self.env_patch,
            mock.patch.object(ev, "CLUSTER_DEV", stub),
            mock.patch.object(ev, "CONTAINER_ARTIFACTS", str(self.remote / "artifacts")),
            mock.patch.object(ev, "CONTAINER_PYTHON", sys.executable),
            mock.patch.object(ev, "CONTAINER_TMP", str(self.tmp / "node_tmp")),
            mock.patch.object(ev, "START_S", 20),
            mock.patch.object(ev, "profile_value", return_value=str(self.remote)),
            mock.patch.object(ev, "stage_tree", return_value="res-eval-0123456789"),
            mock.patch.object(ev, "local_workspace", return_value=str(ws)),
            mock.patch.object(ev, "local_code", side_effect=lambda *_: dict(self.code)),
        ):
            p.start()
            self.patches.append(p)
        self.pool = Pool("amd-rtx", "slurm", {"login": "u@login"})
        self.script = self.tmp / "census.py"
        self.script.write_text(SLURM_SCRIPT)
        self.ckpt = self.tmp / "model_5.pt"
        self.ckpt.write_text("weights")
        self.uuid = "GPU-ab"

    def _claim(self, args: argparse.Namespace, pools: list) -> tuple:
        card = Card("stampede3 (amd-rtx)", "c571-003", 3, "RTX", 0, 97000, 0, "free", job="3557743", uuid=self.uuid)
        with mock.patch.object(res, "probe_all", return_value=[Report("stampede3 (amd-rtx)", "slurm", [card])]):
            return res.claim(args, pools)

    def _eval(self, *argv: str) -> tuple[int, str]:
        base = [str(self.script), "--holder", "me", "--on", "c571-003:3"]
        args = ev.parse_args([*base, "--checkpoint", f"CKPT_A={self.ckpt}", *argv])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            ev.cmd_eval(args, [self.pool], self._claim)
        return cm.exception.code, out.getvalue() + err.getvalue()

    def _leases(self) -> list:
        with ls.locked_store() as leases:
            return list(leases)

    def _stage(self) -> Path:
        root = self.remote / "artifacts" / "res-eval"
        [stage] = [p for p in root.iterdir() if p.name not in ("cache", "work")]
        return stage

    def _status(self, stage: Path) -> str:
        for _ in range(200):
            if (stage / "status").exists():
                return (stage / "status").read_text().strip()
            time.sleep(0.1)
        self.fail(f"no status in {stage}: {(stage / 'log').read_text() if (stage / 'log').exists() else '-'}")

    def test_a_card_the_holders_own_run_is_on_is_waited_for_or_refused(self) -> None:
        """A second launch on the card of a run that still boots waits with --wait and is refused without."""
        rc, out = self._eval("--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease], stage = self._leases(), self._stage()
        self.assertEqual(lease.runner_pid, 0, "a detached run's stage, not its launcher, says it lives")
        rc, out = self._eval("--detach")
        self.assertIn(f"{lease.id}), but a run of yours is on it", str(rc), out)
        sleeps = []

        def stop_first(_: float) -> None:
            sleeps.append(1)
            (stage / "stop").touch()
            self._status(stage)

        real = time.sleep
        with (
            mock.patch.object(res, "WAIT_POLL_S", 0.123),
            mock.patch.object(time, "sleep", side_effect=lambda s: stop_first(s) if s == 0.123 else real(s)),
        ):
            rc, out = self._eval("--detach", "--wait")
        self.assertEqual((rc, len(sleeps)), (0, 1), out)
        self.assertIn(f"using your lease {lease.id}", out)
        [after] = self._leases()
        self.assertEqual((after.id, len(after.stages)), (lease.id, 2), "the same lease, run on once the first ended")

    def test_waiting_on_a_lease_by_id_waits_for_its_run_too(self) -> None:
        rc, out = self._eval("--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease], stage = self._leases(), self._stage()
        args = ev.parse_args([str(self.script), "--holder", "me", "--lease", lease.id, "--detach", "--wait", "1s"])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            ev.cmd_eval(args, [self.pool], self._claim)
        self.assertIn("gave up waiting", str(cm.exception.code))
        (stage / "stop").touch()
        self._status(stage)

    def test_detached_run_executes_on_the_card_and_keeps_its_lease(self) -> None:
        rc, out = self._eval("--detach", "--env", "N=2", "--", "-x")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self.assertEqual(self._status(stage), "0")
        log = (stage / "log").read_text()
        self.assertIn("CUDA_VISIBLE_DEVICES GPU-ab", log)
        self.assertIn("CKPT_A_CONTENT weights", log)
        node_tmp = self.tmp / "node_tmp" / stage.name
        self.assertIn(f"TMPDIR {node_tmp}", log, "a per-run TMPDIR inside the node-local /tmp")
        for _ in range(100):  # the status is written just before the runner's EXIT trap removes TMPDIR
            if not node_tmp.exists():
                break
            time.sleep(0.1)
        self.assertFalse(node_tmp.exists(), "the run's TMPDIR goes with it")
        work = self.remote / "artifacts" / "res-eval" / "work" / stage.name
        self.assertIn(f"CWD {work}", log, "a copied script writes into a work dir that outlives its stage")
        self.assertTrue(work.is_dir())
        self.assertFalse((stage / "env").exists(), "the runner removes the credentials file")
        self.assertTrue((stage / "heartbeat").exists())
        self.assertEqual([x.card for x in self._leases()], ["c571-003:3 (job 3557743)"], "a detached run keeps it")
        calls = self.calls.read_text().splitlines()
        self.assertEqual(calls[0], "JOB=3557743 CLUSTER=amd-rtx")
        self.assertEqual(calls[1:7], ["exec", "--tree", "res-eval-0123456789", "--own-tmp", "--detach", "--log"])
        self.assertIn("ControlPath", out, "the printed stop command goes over the master")
        ev.stage_tree.assert_called_once()
        self.assertEqual(ev.stage_tree.call_args.args[1], {"robot_rl": str(self.src)}, "only the --wt repo is staged")

    def test_a_main_checkout_repo_is_staged_at_its_head_commit(self) -> None:
        """The cluster's copy can be stale (Delta's ignored encoder_cfg): the run gets this machine's HEAD instead."""
        shutil.rmtree(self.main_repo)
        _git_repo(self.main_repo)
        head = subprocess.run(["git", "-C", str(self.main_repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.code = {"hcrl_isaaclab": str(self.main_repo)}
        rc, out = self._eval("--detach")
        self.assertEqual(rc, 0, out)
        self._status(self._stage())
        ev.stage_tree.assert_called_once()
        self.assertEqual(ev.stage_tree.call_args.args[1], {"hcrl_isaaclab": head.stdout.strip()})
        self.assertIn("(main checkout HEAD)", (self._stage() / "MANIFEST").read_text())

    def test_an_asset_repo_the_set_lacks_ships_at_its_main_checkouts_head_and_is_recorded(self) -> None:
        """A cluster with no `default` tree would give the run its old shared copy (Delta's t1.urdf)."""
        robots = self.main_repo.parent / "hcrl_robots"
        _git_repo(robots)
        head = subprocess.run(
            ["git", "-C", str(robots), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        rc, out = self._eval("--detach")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self._status(stage)
        self.assertEqual(ev.stage_tree.call_args.args[2], {"hcrl_robots": head})
        refs = json.loads((stage / "wandb_config.yaml").read_text())["pls_refs"]["value"]
        self.assertEqual(refs["repos"]["hcrl_robots"], {"commit": head, "dirty": 0})
        self.assertIn(f"hcrl_robots {robots} {head[:12]} (data, main checkout HEAD)", (stage / "MANIFEST").read_text())

    def test_a_cluster_whose_shared_data_differs_is_refused_unless_kept_and_then_recorded(self) -> None:
        _git_repo(self.main_repo.parent / "motion_datasets")
        with mock.patch.object(ev, "stale_data", return_value=["motion_datasets/lafan1/a.pt"]):
            rc, out = self._eval("--detach")
            self.assertIn("motion_datasets/lafan1/a.pt", str(rc) + out)
            self.assertIn("pls stage --on amd-rtx data", str(rc) + out)
            self.assertEqual(self._leases(), [], "the refusal gives the card back")
            ev.stage_tree.assert_not_called()
            rc, out = self._eval("--detach", "--keep-cluster-data")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self._status(stage)
        shared = json.loads((stage / "wandb_config.yaml").read_text())["pls_refs"]["value"]["shared_data"]
        self.assertEqual(shared["motion_datasets"]["cluster_differs"], ["motion_datasets/lafan1/a.pt"])
        self.assertEqual(len(shared["motion_datasets"]["commit"]), 40)
        self.assertIn("WARNING", out)

    def test_a_relaunch_runs_on_differing_or_unreadable_data_and_warns_only_of_what_is_new(self) -> None:
        robots = self.main_repo.parent / "hcrl_robots"
        _git_repo(robots)
        _git_repo(self.main_repo.parent / "motion_datasets")
        t = mock.Mock(pool="amd-rtx")
        for stale, want in (
            (["motion_datasets/a.pt"], ""),
            (["motion_datasets/a.pt", "motion_datasets/b.pt"], "motion_datasets/b.pt"),
            (None, "could not compare"),
        ):
            err = io.StringIO()
            with mock.patch.object(ev, "stale_data", return_value=stale), contextlib.redirect_stderr(err):
                ev.refuse_stale_data(t, True, ["motion_datasets/a.pt"])
            self.assertIn(want, err.getvalue())
            self.assertEqual("WARNING" in err.getvalue(), bool(want))
            self.assertNotIn("a.pt", err.getvalue())
        with mock.patch.object(ev, "stale_data", return_value=["motion_datasets/a.pt"]):
            rc, out = self._eval("--detach", "--keep-cluster-data", "--cluster-assets")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self._status(stage)
        self.assertEqual(ev.stage_tree.call_args.args[2], {}, "no robot repo from here: the cluster's, as it launched")
        self.assertNotIn(
            "hcrl_robots", json.loads((stage / "wandb_config.yaml").read_text())["pls_refs"]["value"]["repos"]
        )
        self.assertIn("recorded no robot repo commit", out)

    def test_a_repo_that_is_not_a_git_checkout_runs_the_clusters_copy(self) -> None:
        """Nothing to ship at a commit: the run uses the cluster's copy, and the MANIFEST says why."""
        self.code = {"hcrl_isaaclab": str(self.main_repo)}
        rc, out = self._eval("--detach")
        self.assertEqual(rc, 0, out)
        self._status(self._stage())
        ev.stage_tree.assert_not_called()
        self.assertNotIn("--tree", self.calls.read_text().splitlines())
        self.assertIn("not a git checkout here", (self._stage() / "MANIFEST").read_text())

    def test_foreground_run_streams_releases_and_cleans_up(self) -> None:
        rc, out = self._eval("--env", "N=7")
        self.assertEqual(rc, 0, out)
        self.assertIn("CUDA_VISIBLE_DEVICES GPU-ab", out)
        self.assertIn("N 7", out)
        self.assertEqual(self._leases(), [])
        left = [p.name for p in (self.remote / "artifacts" / "res-eval").iterdir()]
        self.assertEqual(left, ["work"], "the stage goes after a success; its work dir stays")

    def test_a_timeout_stops_the_run_through_its_stop_file(self) -> None:
        rc, out = self._eval("--env", "MODE=hang", "--timeout", "3s", "--stall", "0s")
        self.assertEqual(rc, ev.TIMED_OUT, out)
        self.assertIn("killed the run (gone)", out)
        pid = int(next(line.split()[1] for line in out.splitlines() if line.startswith("PID ")))
        self.assertFalse(_alive(pid), "the script's process group is gone")
        self.assertEqual(self._leases(), [])

    def test_a_traceback_with_exit_zero_is_a_failed_status(self) -> None:
        rc, out = self._eval("--detach", "--env", "MODE=traceback")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self._status(self._stage()), "1")

    def test_a_run_stopped_before_its_step_starts_never_launches(self) -> None:
        t = ev.Target("amd-rtx", "slurm", "c571-003", 3, "u@login", str(self.remote), str(self.remote / "artifacts"),
                      job="3557743", uuid=self.uuid)  # fmt: skip
        stage = ev.Stage(t)
        stage.make()
        Path(stage.dir, "env").write_text("SECRET=x\n")
        Path(stage.dir, "MANIFEST").write_text("")
        Path(stage.dir, "stop").touch()
        runner = ev.slurm_runner_script(t, stage.dir, str(self.script), [], stage.dir)
        Path(stage.dir, "run.sh").write_text(runner)
        rc = subprocess.run(["bash", f"{stage.dir}/run.sh"], capture_output=True, text=True)
        self.assertEqual(rc.returncode, 130)
        self.assertEqual(Path(stage.dir, "status").read_text().strip(), "130")
        self.assertNotIn("PID", Path(stage.dir, "log").read_text(), "the script never ran")
        self.assertFalse(Path(stage.dir, "env").exists(), "and its credentials are gone")

    def test_an_install_root_reaches_the_step_and_runs_its_python(self) -> None:
        root = self.tmp / "isaac3"
        (root / "venv" / "bin").mkdir(parents=True)
        (root / "venv" / "bin" / "python").symlink_to(sys.executable)
        rc, out = self._eval("--root", str(root), "--env", "N=3")
        self.assertEqual(rc, 0, out)
        self.assertIn("N 3", out)
        calls = self.calls.read_text().splitlines()
        self.assertEqual(calls[calls.index("--root") + 1], str(root), "develop exec runs the step in the root's image")
        self.assertIn(f"python {root}/venv (--root)", out, "the MANIFEST names the root")

    def test_the_runs_refs_reach_its_wandb_config(self) -> None:
        rc, out = self._eval("--detach")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self._status(stage)
        config = (stage / "wandb_config.yaml").read_text()
        self.assertIn(f"DEFAULTS {config}", (stage / "log").read_text(), "the run's cwd has it, where wandb.init looks")
        refs = json.loads(config)["pls_refs"]["value"]
        head = subprocess.run(["git", "-C", str(self.src), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.assertEqual(refs["repos"], {"robot_rl": {"commit": head.stdout.strip(), "dirty": 0}})
        self.assertEqual(refs["tree"], "res-eval-0123456789", "a replay can reuse the staged tree")
        self.assertEqual(refs["manifest"], (stage / "MANIFEST").read_text().splitlines())

    def test_a_dirty_worktree_is_refused_before_a_lease(self) -> None:
        (self.src / "mod.py").write_text("x = 2\n")
        rc, _ = self._eval("--wt", "wt")
        self.assertIn("robot_rl (1 changed)", str(rc))
        self.assertIn("--allow-dirty", str(rc))
        self.assertEqual(self._leases(), [])
        rc, out = self._eval("--wt", "wt", "--allow-dirty", "--detach")
        self.assertEqual(rc, 0, out)
        stage = self._stage()
        self._status(stage)
        self.assertIn("--allow-dirty", (stage / "MANIFEST").read_text())
        refs = json.loads((stage / "wandb_config.yaml").read_text())["pls_refs"]["value"]
        self.assertEqual(refs["repos"]["robot_rl"]["dirty"], 1)

    def test_venv_is_refused_on_a_slurm_card(self) -> None:
        rc, _ = self._eval("--venv", "hcrl_sim2real[mjx]")
        self.assertIn("--venv runs on box cards only", str(rc))
        self.assertEqual(self._leases(), [])

    def test_a_card_the_step_cannot_see_fails_fast(self) -> None:
        self.uuid = "GPU-elsewhere"
        rc, out = self._eval()
        self.assertEqual(rc, 98, out)
        self.assertIn("is not visible in this step", out)
        self.assertEqual(self._leases(), [])

    def test_a_run_that_never_starts_releases_and_drops_the_credentials(self) -> None:
        with mock.patch.dict(os.environ, {"FAIL_START": "1"}), mock.patch.object(ev, "START_S", 1):
            rc, _ = self._eval("--detach")
        self.assertIn("did not start", str(rc))
        self.assertEqual(self._leases(), [])
        stage = self._stage()
        self.assertFalse((stage / "env").exists(), "credentials removed when the step never ran")
        self.assertTrue((stage / "stop").exists(), "a late start ends at once")


class PruneStagesTest(unittest.TestCase):
    def test_old_credentials_and_dead_stages_go_live_ones_stay(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        hour, week = time.time() - 3600, time.time() - 10 * 86400

        def stage(name: str, files: dict[str, float], age: float) -> Path:
            d = root / name
            d.mkdir(parents=True)
            for f, when in files.items():
                (d / f).write_text("x")
                os.utime(d / f, (when, when))
            os.utime(d, (age, age))
            return d

        unstarted = stage("unstarted", {"env": hour}, hour)
        finished = stage("finished", {"status": week, "heartbeat": week}, week)
        live = stage("live", {"heartbeat": time.time()}, week)
        old_work = stage("work/abc", {}, week)
        subprocess.run(["bash", "-c", ev._prune_stages(str(root))], check=True)
        self.assertTrue(unstarted.is_dir() and not (unstarted / "env").exists(), "credentials of a run that never ran")
        self.assertFalse(finished.exists())
        self.assertTrue(live.is_dir(), "a run with a fresh heartbeat is never pruned")
        self.assertFalse(old_work.exists())


class EvalRunTest(Isolated):
    """End to end on a stub local pool: the workspace's ilab python is this interpreter."""

    def setUp(self) -> None:
        super().setUp()
        ws = self.tmp / "ws"
        (ws / "ilab" / "bin").mkdir(parents=True)
        (ws / "ilab" / "bin" / "python").symlink_to(sys.executable)
        (ws / "scripts").mkdir()
        for name in ("worktree_env.py", "renamed_projects.py"):
            shutil.copy(RES.parents[1] / name, ws / "scripts")
        for repo in ("hcrl_isaaclab", "robot_rl"):
            (ws / "resources" / repo).mkdir(parents=True)
        self.pool = Pool("local", "local", {"workspace": str(ws), "scratch": str(self.tmp / "scratch")})
        self.script = self.tmp / "probe_script.py"
        self.script.write_text(SCRIPT)
        self.ckpt = self.tmp / "model_5.pt"
        self.ckpt.write_text("weights")
        self.card = Card("local", "box", 1, "RTX", 0, 32000, 0, "free", uuid="GPU-1")
        self.report = Report("local", "local", [self.card], owner="me")

    def _claim(self, args: argparse.Namespace, pools: list) -> tuple:
        with mock.patch.object(res, "probe_all", return_value=[self.report]):
            return res.claim(args, pools)

    def _eval(self, *argv: str) -> tuple[int, str]:
        args = ev.parse_args([str(self.script), "--holder", "me", *argv])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            ev.cmd_eval(args, [self.pool], self._claim)
        return cm.exception.code, out.getvalue() + err.getvalue()

    def _leases(self) -> list:
        with ls.locked_store() as leases:
            return list(leases)

    def _stages(self) -> list[Path]:
        root = self.tmp / "scratch" / "res-eval"
        return [p for p in root.iterdir() if p.name not in ("cache", "artifacts", "code")] if root.is_dir() else []

    def _pid(self, out: str) -> int:
        return int(next(line.split()[1] for line in out.splitlines() if line.startswith("PID ")))

    def test_success_passes_args_env_and_checkpoint_then_cleans_up(self) -> None:
        rc, out = self._eval(
            "--any", "--checkpoint", f"CKPT_A={self.ckpt}", "--env", "MODE=ok", "--", "--n", "a b", "*"
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("ARGV ['--n', 'a b', '*']", out)
        self.assertIn("CKPT_A_CONTENT weights", out)
        self.assertIn("MODE ok", out)
        self.assertIn("CUDA_VISIBLE_DEVICES GPU-1", out)
        self.assertIn("RES_EVAL_DEVICE cuda:0", out)
        self.assertIn("robot_rl " + str(self.tmp / "ws" / "resources" / "robot_rl"), out, "MANIFEST is printed")
        self.assertEqual(self._leases(), [])
        self.assertEqual(self._stages(), [], "stage dir not removed")

    def test_a_command_runs_as_given_from_the_workspace_with_the_venv_first_on_path(self) -> None:
        line = 'echo "CMD [$1] $MODE $(command -v python)"; pwd; echo "STAGED $(ls "$PLS_RESOURCES" | tr "\\n" " ")"'
        args = ev.parse_args([
            "--cmd",
            "bash",
            "--holder",
            "me",
            "--any",
            "--env",
            "MODE=ok",
            "--",
            "-c",
            line,
            "x",
            "a b",
        ])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            ev.cmd_eval(args, [self.pool], self._claim)
        text = out.getvalue() + err.getvalue()
        self.assertEqual(cm.exception.code, 0, text)
        self.assertIn(f"CMD [a b] ok {self.tmp / 'ws' / 'ilab' / 'bin' / 'python'}", text)
        self.assertIn(f"\n{self.tmp / 'ws'}\n", text)
        staged = next(x for x in text.splitlines() if x.startswith("STAGED "))
        self.assertIn("robot_rl", staged.split(), "$PLS_RESOURCES holds the run's staged repos")
        self.assertEqual(self._leases(), [])

    def test_a_checkpoint_placeholder_in_the_args_becomes_its_path(self) -> None:
        rc, out = self._eval(
            "--any", "--checkpoint", f"CKPT_A={self.ckpt}", "--", "--checkpoint", "{CKPT_A}", "--other={CKPT_A}", "{X}"
        )
        self.assertEqual(rc, 0, out)
        argv = next(line for line in out.splitlines() if line.startswith("ARGV "))
        path = next(line.split(" ", 1)[1] for line in out.splitlines() if line.startswith("CKPT_A "))
        self.assertIn(f"'--checkpoint', '{path}', '--other={path}', '{{X}}'", argv, "unknown braces stay as written")

    def test_failure_status_propagates_keeps_the_log_and_releases(self) -> None:
        rc, out = self._eval("--any", "--env", "MODE=fail")
        self.assertEqual(rc, 3, out)
        self.assertEqual(self._leases(), [])
        [stage] = self._stages()
        self.assertIn("MODE fail", (stage / "log").read_text())
        self.assertFalse((stage / "env").exists(), "credentials file removed even on failure")

    def test_traceback_with_exit_zero_is_failure(self) -> None:
        rc, out = self._eval("--any", "--env", "MODE=traceback")
        self.assertEqual(rc, 1, out)

    def test_a_timeout_kills_the_process_group_and_releases(self) -> None:
        start = time.monotonic()
        rc, out = self._eval("--any", "--env", "MODE=hang", "--timeout", "2s", "--stall", "0s")
        self.assertEqual(rc, ev.TIMED_OUT, out)
        self.assertLess(time.monotonic() - start, 60)
        self.assertIn("killed the run (gone)", out)
        self.assertFalse(_alive(self._pid(out)))
        self.assertEqual(self._leases(), [])

    def test_a_timeout_fires_on_a_script_that_prints_often(self) -> None:
        start = time.monotonic()
        rc, out = self._eval("--any", "--env", "MODE=chatty", "--timeout", "3s", "--stall", "0")
        self.assertEqual(rc, ev.TIMED_OUT, out[-300:])
        self.assertLess(time.monotonic() - start, 20)
        self.assertFalse(_alive(self._pid(out)))

    def test_sigterm_to_res_eval_kills_the_run_and_releases(self) -> None:
        timer = threading.Timer(3, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            rc, out = self._eval("--any", "--env", "MODE=hang")
        finally:
            timer.cancel()
        self.assertEqual(rc, 130, out)
        self.assertIn("interrupted (SIGTERM)", out)
        self.assertFalse(_alive(self._pid(out)))
        self.assertEqual(self._leases(), [])
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_any_exception_after_the_start_kills_the_run(self) -> None:
        pids = []

        def broken(stage: ev.Stage, argv: list, timeout: float, stall: float, lease: tuple = ("", "")) -> int:
            proc = stage.start(argv)
            pids.append(int(next(x for x in proc.stdout if x.startswith("PID ")).split()[1]))
            raise BrokenPipeError

        args = ev.parse_args([str(self.script), "--holder", "me", "--any"])
        with (
            mock.patch.object(ev, "run", side_effect=broken),
            mock.patch.dict(os.environ, {"MODE": "hang"}),
            self.assertRaises(BrokenPipeError),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            ev.cmd_eval(args, [self.pool], self._claim)
        self.assertFalse(_alive(pids[0]))
        self.assertEqual(self._leases(), [])

    def test_a_run_that_survives_the_kill_keeps_its_lease(self) -> None:
        def stuck(stage: ev.Stage, argv: list, timeout: float, stall: float, lease: tuple = ("", "")) -> int:
            stage.start(argv)
            raise KeyboardInterrupt

        with mock.patch.object(ev, "run", side_effect=stuck), mock.patch.object(ev.Stage, "kill", return_value=False):
            _, out = self._eval("--any", "--env", "MODE=hang")
        self.assertIn("KEPT lease", out)
        self.assertEqual(len(self._leases()), 1)
        [stage] = self._stages()
        with contextlib.suppress(ProcessLookupError):  # the kill this test stubbed out
            os.killpg(int((stage / "pid").read_text()), signal.SIGKILL)

    def test_a_stall_kills_the_run(self) -> None:
        rc, out = self._eval("--any", "--env", "MODE=hang", "--stall", "2s")
        self.assertEqual(rc, ev.TIMED_OUT, out)
        self.assertIn("stalled", out)
        self.assertFalse(_alive(self._pid(out)))

    def test_an_interrupt_kills_the_run_and_releases(self) -> None:
        real_run = ev.run

        def interrupted(stage: ev.Stage, argv: list, timeout: float, stall: float, lease: tuple = ("", "")) -> int:
            stage.start(argv)
            time.sleep(3)
            raise KeyboardInterrupt

        with mock.patch.object(ev, "run", side_effect=interrupted):
            rc, out = self._eval("--any", "--env", "MODE=hang")
        self.assertIs(ev.run, real_run)
        self.assertEqual(rc, 130, out)
        self.assertIn("interrupted", out)
        self.assertIn("stopped the run (gone)", out)
        self.assertEqual(self._leases(), [])

    def test_an_error_while_staging_still_releases(self) -> None:
        with mock.patch.object(ev, "fetch_checkpoint", side_effect=SystemExit("[res] could not fetch")):
            rc, _ = self._eval("--any", "--checkpoint", "ent/proj/run")
        self.assertIn("could not fetch", str(rc))
        self.assertEqual(self._leases(), [])

    def test_each_run_gets_its_own_tmpdir(self) -> None:
        tmpdirs = [line for _ in range(2) for line in self._eval("--any")[1].splitlines() if line.startswith("TMPDIR")]
        self.assertEqual(len(set(tmpdirs)), 2)

    def test_a_passed_lease_is_left_alone(self) -> None:
        [(lease, _, _)], _ = self._claim(
            argparse.Namespace(
                cards=["box:1"], any=False, count=1, min_free_gb=0, pool=None, holder="me", note="", for_=0.0
            ),
            [self.pool],
        )
        rc, out = self._eval("--lease", lease.id, "--env", "MODE=fail")
        self.assertEqual(rc, 3, out)
        self.assertEqual([x.id for x in self._leases()], [lease.id])

    def test_someone_elses_lease_is_refused(self) -> None:
        [(lease, _, _)], _ = self._claim(
            argparse.Namespace(
                cards=["box:1"], any=False, count=1, min_free_gb=0, pool=None, holder="other", note="", for_=0.0
            ),
            [self.pool],
        )
        rc, _ = self._eval("--lease", lease.id)
        self.assertIn("held by other", str(rc))

    def test_a_repo_script_runs_from_its_repo_with_sibling_imports(self) -> None:
        scripts = self.tmp / "ws" / "resources" / "robot_rl" / "scripts"
        scripts.mkdir()
        (scripts / "helper.py").write_text("NAME = 'helper ok'\n")
        (scripts / "train.py").write_text(
            "import os, sys\nsys.path.insert(0, os.path.dirname(__file__))\nimport helper\n"
            "print('CWD', os.getcwd())\nprint('HELPER', helper.NAME)\n"
        )
        self.script = "robot_rl:scripts/train.py"
        with mock.patch.object(ev, "local_workspace", return_value=str(self.tmp / "ws")):
            rc, out = self._eval("--any")
            _, out2 = self._eval("--any")
        self.assertEqual(rc, 0, out)
        self.assertIn("HELPER helper ok", out)
        cwd = Path(next(line.split(" ", 1)[1] for line in out.splitlines() if line.startswith("CWD ")))
        self.assertEqual(cwd.parent, self.tmp / "scratch" / "res-eval" / "work")
        self.assertTrue(cwd.is_dir(), "the work dir is kept after the run")
        cwd2 = next(line.split(" ", 1)[1] for line in out2.splitlines() if line.startswith("CWD "))
        self.assertNotEqual(str(cwd), cwd2, "each run gets its own work dir")

    def test_the_deploy_repo_ships_and_its_variable_points_at_it(self) -> None:
        deploy = self.tmp / "ws" / "resources" / "booster-deploy"
        deploy.mkdir()
        self.script.write_text(
            "import os\nprint('ROOT', os.environ.get('BOOSTER_DEPLOY_ROOT'))\nprint('PP', os.environ.get('PYTHONPATH'))\n"
        )
        rc, out = self._eval("--any")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"ROOT {deploy}", out)
        pythonpath = next(line for line in out.splitlines() if line.startswith("PP "))
        self.assertNotIn("booster-deploy", pythonpath, "read through its variable, never imported")
        self.assertIn("robot_rl", pythonpath)
        rc, out = self._eval("--any", "--env", "BOOSTER_DEPLOY_ROOT=/mine")
        self.assertEqual(rc, 0, out)
        self.assertIn("ROOT /mine", out, "an explicit --env wins")

    def test_a_repo_script_runs_beside_an_importable_asset_repo(self) -> None:
        """An importable asset repo (ssti_robots) follows the shipped repos on PYTHONPATH; the script's root is still
        its own repo."""
        assets = self.tmp / "ws" / "resources" / "ssti_robots"
        assets.mkdir()
        (assets / "pyproject.toml").write_text("[project]\nname = 'ssti_robots'\n")
        scripts = self.tmp / "ws" / "resources" / "robot_rl" / "scripts"
        scripts.mkdir()
        (scripts / "train.py").write_text("print('RAN')\n")
        self.script = "robot_rl:scripts/train.py"
        with mock.patch.object(ev, "local_workspace", return_value=str(self.tmp / "ws")):
            rc, out = self._eval("--any")
        self.assertEqual(rc, 0, out)
        self.assertIn("RAN", out)

    def test_a_holosoma_script_of_a_wt_set_runs_its_worktree_with_its_package_imported(self) -> None:
        """``holosoma:src/...`` resolves to the set's holosoma worktree, which imports from its src/ package; the
        MANIFEST lists it."""
        holo = self.tmp / "ws" / "resources" / "holosoma"
        holo.mkdir()
        wt = holo / "worktrees" / "wt"
        _git_repo(wt)
        pkg = wt / "src" / "holosoma_retargeting" / "holosoma_retargeting"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg.parent / "examples").mkdir()
        (pkg.parent / "examples" / "probe.py").write_text(
            "import holosoma_retargeting as h, os\nprint('FILE', h.__file__)\nprint('RES', os.environ['PLS_RESOURCES'])\n"
        )
        subprocess.run(["git", "-C", str(wt), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(wt), "commit", "-qm", "pkg"], check=True)
        self.script = "holosoma:src/holosoma_retargeting/examples/probe.py"
        with mock.patch.object(ev, "local_workspace", return_value=str(self.tmp / "ws")):
            rc, out = self._eval("--any", "--wt", "wt")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"FILE {pkg / '__init__.py'}", out)
        self.assertIn(f"holosoma {wt} ", out, "MANIFEST is printed with holosoma's line")

    def test_a_renamed_repos_script_runs_from_its_worktree_in_the_set(self) -> None:
        resources = self.tmp / "ws" / "resources"
        (resources / "fbexplore_tasks").mkdir()
        wt = resources / "hhlm_tasks" / "worktrees" / "feat"
        (wt / "scripts").mkdir(parents=True)
        (wt / "scripts" / "x.py").write_text("print('RAN')\n")
        (self.tmp / "ws" / "gitman.yaml").write_text(
            "".join(f"- name: {n}\n" for n in ("hcrl_isaaclab", "robot_rl", "fbexplore_tasks"))
        )
        self.script = "hhlm_tasks:scripts/x.py"
        with mock.patch.object(ev, "local_workspace", return_value=str(self.tmp / "ws")):
            self.assertEqual(ev.local_code(str(self.tmp / "ws"), "feat")["fbexplore_tasks"], str(wt))
            rc, out = self._eval("--any", "--wt", "feat")
        self.assertEqual(rc, 0, out)
        self.assertIn("RAN", out)

    def test_an_unshipped_repo_script_is_refused_before_a_lease(self) -> None:
        self.script = "nope:scripts/train.py"
        with mock.patch.object(ev, "local_workspace", return_value=str(self.tmp / "ws")):
            rc, _ = self._eval("--any")
        self.assertIn("not a shipped repo", str(rc))
        self.assertEqual(self._leases(), [])

    def test_a_detached_train_run_is_followed_to_its_watch_verdict_unless_no_watch(self) -> None:
        self.script = self.tmp / "train.py"
        self.script.write_text("print('Learning iteration 0/40', flush=True)\nimport time; time.sleep(30)\n")
        watched = []
        with (
            mock.patch.object(follow, "POLL_S", 0.2),
            mock.patch.object(follow, "watch", lambda st, run, target, label, **kw: watched.append(target) or 4),
        ):
            rc, out = self._eval("--any", "--detach", "--", "--video", "on")
            self.assertEqual((rc, watched), (4, [40]), out)
            self._stop_all()
            rc, out = self._eval("--any", "--detach", "--no-watch")
            self._stop_all()
        self.assertEqual((rc, watched), (0, [40]), out)

    def _stop_all(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            for lease in self._leases():
                ev.cmd_stop(f"lease:{lease.id}", "me", [self.pool])

    def test_detach_returns_at_once_and_keeps_the_lease(self) -> None:
        start = time.monotonic()
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        self.assertLess(time.monotonic() - start, 15)
        self.assertEqual(len(self._leases()), 1)
        self.assertIn("lease", out)
        [stage] = self._stages()
        for _ in range(50):
            if "PID " in (stage / "log").read_text() if (stage / "log").exists() else False:
                break
            time.sleep(0.2)
        pid = self._pid((stage / "log").read_text())
        self.assertTrue(_alive(pid))
        runner = Path(f"/proc/{(stage / 'pid').read_text()}/stat").read_text().rsplit(")", 1)[1].split()
        self.assertEqual((stage / "wrapper.log").read_text(), "", "the run's output goes to its log alone")
        self.assertNotEqual(int(runner[1]), os.getpid(), "a kill of the launch's process tree misses the run")
        self.assertFalse((stage / "env").exists(), "credentials removed once the run read them")
        [lease] = self._leases()
        self.assertEqual(lease.stage, str(stage), "the lease records the detached run's stage")
        self.assertIn(f"pls run --stop {lease.id} --holder me", out)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(ev.cmd_stop(f"lease:{lease.id}", "me", [self.pool]), 0, err.getvalue())
        self.assertFalse(_alive(pid), "the run's process group is gone")
        self.assertEqual(self._leases(), [], "the lease is released once the run is gone")
        self.assertTrue((stage / "log").exists(), "a stopped run keeps its log")

    def test_stop_ends_every_detached_run_on_a_lease(self) -> None:
        """Several --detach runs on one lease (a trainer and its recorders) all stop before the lease is released."""
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        rc, out = self._eval("--lease", lease.id, "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        stages = self._stages()
        self.assertEqual(len(stages), 2)
        [lease] = self._leases()
        self.assertEqual(lease.stages, [str(s) for s in sorted(stages, key=lambda s: lease.stages.index(str(s)))])
        pids = []
        for stage in stages:
            for _ in range(50):
                if (stage / "log").exists() and "PID " in (stage / "log").read_text():
                    break
                time.sleep(0.2)
            pids.append(self._pid((stage / "log").read_text()))
        self.assertTrue(all(_alive(p) for p in pids))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0)
        self.assertFalse(any(_alive(p) for p in pids), "both runs are gone, not just the newest")
        self.assertEqual(self._leases(), [])

    def test_stop_keep_lease_leaves_the_card_held_for_a_relaunch(self) -> None:
        """--keep-lease stops the run but keeps its lease, with no run recorded, so a relaunch can use it."""
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool], keep_lease=True), 0, err.getvalue())
        self.assertIn("KEPT lease", err.getvalue())
        [kept] = self._leases()
        self.assertEqual((kept.id, kept.stages, kept.stage), (lease.id, [], ""))
        self.assertGreater(kept.last_active, time.time() - 60, "the relaunch gets a full idle window")
        rc, out = self._eval("--lease", lease.id, "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0)
        self.assertEqual(self._leases(), [], "a plain --stop still releases")

    def test_stop_keeps_a_lease_a_live_foreground_run_joined(self) -> None:
        """Stopping the detached run that claimed a lease leaves it held while a run that joined it still lives."""
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        with ls.locked_store() as leases:
            leases[0].joined = [4242]
        err = io.StringIO()
        with mock.patch.object(ls, "pls_run_live", lambda pid: pid == 4242), contextlib.redirect_stderr(err):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0, err.getvalue())
        self.assertIn("for the run that joined it", err.getvalue())
        [kept] = self._leases()
        self.assertEqual((kept.id, kept.stages, kept.stage), (lease.id, [], ""))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev._release_claimed([lease.id], ""), set(), "the joiner gone, it releases")

    def test_stop_drops_a_finished_runs_record_instead_of_keeping_the_lease(self) -> None:
        """A transferred lease may record the previous holder's ended run: stopping the live one still releases it."""
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        live = Path(lease.stage)
        done = self.tmp / "finished-stage"
        done.mkdir()
        (done / "heartbeat").touch()
        (done / "status").write_text("0\n")  # the earlier run ended and drained its card
        with ls.locked_store() as leases:
            leases[0].stages = [str(done), str(live)]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool], live.name), 0, err.getvalue())
        self.assertIn("already ended", err.getvalue())
        self.assertEqual(self._leases(), [], "no live run is left, so the card is released")

    def test_stop_one_stage_keeps_the_lease_for_its_other_run(self) -> None:
        """--stage stops one of a lease's runs; the other keeps running and the lease, until it is stopped too."""
        for argv in (("--any",), None):
            [held] = self._leases() if argv is None else [None]
            rc, out = self._eval(*(argv or ("--lease", held.id)), "--detach", "--env", "MODE=hang")
            self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        first, second = (Path(d) for d in lease.stages)
        pids = {}
        for stage in (first, second):
            for _ in range(50):
                if (stage / "log").exists() and "PID " in (stage / "log").read_text():
                    break
                time.sleep(0.2)
            pids[stage] = self._pid((stage / "log").read_text())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ev.cmd_stop(lease.id, "me", [self.pool], "nosuchstage")
        with ls.locked_store() as leases:  # the first run also spanned another card (--gpus): its lease names only it
            leases.append(dataclasses.replace(lease, id="rank1", key=lease.key + "-1", stage=str(first),
                                              stages=[str(first)]))  # fmt: skip
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool], first.name), 0)
        self.assertFalse(_alive(pids[first]))
        self.assertTrue(_alive(pids[second]), "the lease's other run keeps going")
        [lease] = self._leases()  # the other card's lease, left with no run, is released
        self.assertEqual((lease.stages, lease.stage), ([str(second)], str(second)))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool], str(second)), 0)  # a full stage dir works too
        self.assertFalse(_alive(pids[second]))
        self.assertEqual(self._leases(), [], "the last run's stop releases the lease")

    def test_stop_keeps_a_card_lease_reused_for_a_later_run(self) -> None:
        """A --gpus run's other-card lease reused for a new run keeps its card; a pruned stage dir is no error."""
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        pruned = str(self.tmp / "pruned-stage")  # a restage deleted it
        with ls.locked_store() as leases:
            leases[0].stages.insert(0, pruned)
            leases.append(dataclasses.replace(lease, id="rank1", key=lease.key + "-1", stages=[lease.stage]))
            leases.append(
                dataclasses.replace(
                    lease, id="reused", key=lease.key + "-2", stage="/later/run", stages=[lease.stage, "/later/run"]
                )
            )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0, "a pruned stage counts as ended")
        self.assertEqual([x.id for x in self._leases()], ["reused"], "a lease with a live later run keeps its card")

    def test_stop_releases_every_card_of_a_multi_gpu_run(self) -> None:
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        with ls.locked_store() as leases:  # the other cards of a --gpus run, and an unrelated run's card
            leases.append(dataclasses.replace(lease, id="rank1", key=lease.key + "-1", card=lease.card + "-1"))
            leases.append(
                dataclasses.replace(
                    lease,
                    id="other",
                    key=lease.key + "-2",
                    card=lease.card + "-2",
                    stage="/elsewhere",
                    stages=["/elsewhere"],
                )
            )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0)
        self.assertEqual([x.id for x in self._leases()], ["other"], "every lease naming the run's stage is released")

    def test_a_scripts_own_stop_flag_is_passed_through(self) -> None:
        """--stop after -- belongs to the script: main() runs the script instead of stopping a lease."""
        with (
            mock.patch.object(ev, "cmd_eval") as run,
            mock.patch.object(ev, "cmd_stop") as stop,
            mock.patch.object(res, "load_pools", return_value=[self.pool]),
        ):
            ev.main([str(self.script), "--holder", "me", "--any", "--", "--stop", "5"])
        stop.assert_not_called()
        self.assertEqual(run.call_args.args[0].script_args, ["--stop", "5"])

    def test_stop_refuses_another_holders_lease_and_keeps_a_live_runs(self) -> None:
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        [lease] = self._leases()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            ev.cmd_stop(lease.id, "someone-else", [self.pool])
        self.assertIn("held by me", str(cm.exception.code))
        with mock.patch.object(ev.Stage, "kill", return_value=False), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 1, "a run that may still live keeps the lease")
        self.assertEqual(len(self._leases()), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev.cmd_stop(lease.id, "me", [self.pool]), 0)
        self.assertEqual(self._leases(), [])

    def test_the_device_placeholder_reaches_the_script_filled(self) -> None:
        rc, out = self._eval("--any", "--env", "MODE=ok", "--", "--device", "{DEVICE}")
        self.assertEqual(rc, 0, out)
        want = ev.run_device(ev.make_target(self.pool, "box", 1))
        self.assertIn(f"ARGV ['--device', '{want}']", out)

    def test_a_wrong_device_is_refused_before_staging_and_frees_the_lease(self) -> None:
        rc, _ = self._eval("--any", "--", "--device", "cuda:7")
        self.assertIn("{DEVICE}", str(rc))
        self.assertEqual(self._leases(), [], "the lease is released")
        self.assertEqual(self._stages(), [], "nothing was staged")

    def test_an_install_root_runs_the_script_with_its_python(self) -> None:
        root = self.tmp / "isaac3"
        (root / "venv" / "bin").mkdir(parents=True)
        (root / "venv" / "bin" / "python").symlink_to(sys.executable)
        rc, out = self._eval("--any", "--root", str(root), "--env", "MODE=ok")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"python={root}/venv/bin/python", out)
        self.assertIn(f"python {root}/venv (--root)", out, "the MANIFEST names the root")
        self.assertIn("MODE ok", out)

    def test_a_missing_root_venv_fails_the_run(self) -> None:
        rc, out = self._eval("--any", "--root", str(self.tmp / "nowhere"))
        self.assertEqual(rc, 97, out)
        self.assertIn("no Isaac Lab root venv", out)

    def test_root_and_venv_are_exclusive(self) -> None:
        rc, _ = self._eval("--any", "--root", "/r", "--venv", "hcrl_sim2real[mjx]")
        self.assertIn("pass one", str(rc))

    def test_min_free_disk_gb_refuses_to_stage_on_a_full_disk_and_releases(self) -> None:
        self.pool.settings["min_free_disk_gb"] = 10**9
        rc, _ = self._eval("--any", "--env", "MODE=ok")
        self.assertIn("below the pool's min_free_disk_gb 1000000000: nothing staged", str(rc))
        self.assertIn(str(self.tmp / "scratch"), str(rc))
        self.assertEqual(self._leases(), [], "the lease is released")
        self.assertFalse((self.tmp / "scratch").exists(), "nothing was staged")

    def test_min_free_disk_gb_below_the_free_disk_runs(self) -> None:
        self.pool.settings["min_free_disk_gb"] = 0.001
        rc, out = self._eval("--any", "--env", "MODE=ok")
        self.assertEqual(rc, 0, out)

    def test_a_timeout_over_max_hours_is_refused_and_releases(self) -> None:
        self.pool.settings["max_hours"] = 2
        rc, _ = self._eval("--any", "--timeout", "3h")
        self.assertIn("max_hours 2", str(rc))
        self.assertEqual(self._leases(), [])
        self.assertEqual(self._stages(), [])

    def test_max_hours_stops_a_detached_run_with_no_session_watching(self) -> None:
        self.pool.settings["max_hours"] = 3 / 3600
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang")
        self.assertEqual(rc, 0, out)
        self.assertIn("running with --timeout", out)
        [stage] = self._stages()
        self.assertIn("limit $$ 3 3s", (stage / "run.sh").read_text())
        log, pid = stage / "log", 0
        for _ in range(150):
            text = log.read_text() if log.exists() else ""
            pid = pid or (self._pid(text) if "PID " in text else 0)
            if pid and not _alive(pid):
                break
            time.sleep(0.2)
        self.assertTrue(pid, "the run started")
        self.assertFalse(_alive(pid), "the runner stopped the run at its limit")
        self.assertIn("reached its time limit (3s)", log.read_text())

    def test_a_stall_stops_a_detached_run_with_no_session_watching(self) -> None:
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang", "--stall", "3s")
        self.assertEqual(rc, 0, out)
        [stage] = self._stages()
        log, pid = stage / "log", 0
        for _ in range(150):
            text = log.read_text() if log.exists() else ""
            pid = pid or (self._pid(text) if "PID " in text else 0)
            if pid and not _alive(pid):
                break
            time.sleep(0.2)
        self.assertTrue(pid, "the run started")
        self.assertFalse(_alive(pid), "the runner stopped the silent run")
        self.assertIn("wrote no output for 0 min (3s --stall)", log.read_text())

    def test_a_detached_run_gets_no_stall_check_unless_given(self) -> None:
        rc, out = self._eval("--any", "--detach", "--env", "MODE=hang", "--timeout", "1h")
        self.assertEqual(rc, 0, out)
        [stage] = self._stages()
        self.assertIn("limit $$ 3600 1h 0 ", (stage / "run.sh").read_text())
        self.assertEqual(ev.cmd_stop(self._leases()[0].id, "me", [self.pool]), 0)

    def test_exactly_one_card_selector(self) -> None:
        rc, _ = self._eval("--any", "--on", "box:1")
        self.assertIn("exactly one", str(rc))


class LaunchSlotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        patch = mock.patch.object(ev, "SLOT_DIR", Path(self.tmp))
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_launch_waits_while_every_slot_is_taken(self) -> None:
        """Launches beyond the login's slots wait (saying why once) instead of overflowing its SSH master."""
        first = ev.LaunchSlot("u@login", slots=1).acquire()
        got, err = [], io.StringIO()

        def second() -> None:
            with contextlib.redirect_stderr(err):
                got.append(ev.LaunchSlot("u@login", slots=1).acquire(poll_s=0.05))

        th = threading.Thread(target=second)
        th.start()
        time.sleep(0.3)
        self.assertEqual(got, [], "the second launch waits")
        self.assertEqual(err.getvalue().count("waiting for one to finish"), 1)
        first.release()
        th.join(5)
        self.assertEqual(len(got), 1, "and takes the slot once it frees")
        got[0].release()
        ev.LaunchSlot("other@login", slots=1).acquire().release()  # another login has slots of its own

    def test_a_detached_launch_frees_its_slot_before_the_wait_for_its_start(self) -> None:
        """The wait for a SLURM step's first heartbeat is short checks that hold neither a slot nor a session."""
        slot = ev.LaunchSlot("u@login", slots=1).acquire()
        stage = ev.Stage(mock.Mock(kind="slurm", scratch="/s", job="7"))
        checks = []

        def sh(cmd: str) -> int:
            checks.append(slot.fd is None)
            return 255 if len(checks) == 1 else 1 if len(checks) == 2 else 0  # no session, no beat yet, then a beat

        with (
            mock.patch.object(stage, "_exec_cmd", return_value=(["true"], {})),
            mock.patch.object(stage, "sh", side_effect=sh),
            mock.patch.object(ev, "POLL_S", 0.01),
        ):
            stage.start_detached(["--x"], slot.release)
        self.assertEqual(checks, [True, True, True], "every check runs with the slot free")
        ev.LaunchSlot("u@login", slots=1).acquire().release()  # the next launch takes it at once
        with (
            mock.patch.object(stage, "_exec_cmd", return_value=(["true"], {})),
            mock.patch.object(stage, "sh", return_value=1) as never,
            mock.patch.object(ev, "POLL_S", 0.01),
            mock.patch.object(ev, "START_S", 0.05),
            self.assertRaises(SystemExit) as ctx,
        ):
            stage.start_detached([])
        self.assertIn("did not start", str(ctx.exception.code))
        never.assert_called_with("touch /s/res-eval/" + stage.dir.rsplit("/", 1)[1] + "/stop")
        with (
            mock.patch.object(stage, "_exec_cmd", return_value=(["true"], {})),
            mock.patch.object(stage, "sh", return_value=255) as lost,
            mock.patch.object(ev, "POLL_S", 0.01),
            self.assertRaises(SystemExit),
        ):
            stage.start_detached([])
        self.assertEqual(lost.call_count, ev.BEAT_LOST + 1, "a lost login ends the wait (then the stop attempt)")

    def test_an_ssh_failure_names_its_cause_once(self) -> None:
        t = mock.Mock(ssh="u@login", ssh_opts=["-o", "x"])
        err = io.StringIO()
        with (
            mock.patch.object(ev, "_EXPLAINED", set()),
            mock.patch.object(ev.subprocess, "run", return_value=mock.Mock(returncode=0)),
            contextlib.redirect_stderr(err),
        ):
            ev.explain_ssh_failure(t)
            ev.explain_ssh_failure(t)
        self.assertEqual(err.getvalue().count("had no free session"), 1, err.getvalue())


class OwnCardTest(unittest.TestCase):
    """`--on host:gpu` on a node two jobs share means the card of the job the caller's lease is on."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = mock.patch.object(ev.ls, "STORE", Path(tmp.name) / "leases.json")
        p.start()
        self.addCleanup(p.stop)
        with ev.ls.locked_store() as leases:
            # SLURM leases record their card as res.claim writes it: the label `host:gpu (job J)`
            leases.append(ev.ls.Lease("a6de9c", "k1", "c571-003:6 (job 3747515)", "horizon", "Latent", job="3747515"))
            leases.append(ev.ls.Lease("b1", "k2", "c571-003:7 (job 3747515)", "horizon", "Kick", job="3747515"))
            leases.append(ev.ls.Lease("d1", "k4", "pepi:2", "larg", "Latent"))
            leases.append(ev.ls.Lease("c1", "k3", "pepi:-1", "larg", "Latent", cpus=4))

    def test_the_callers_own_slurm_card_gets_its_leases_job(self) -> None:
        self.assertEqual(ev.own_card("c571-003:3747515:6", "Latent"), "c571-003:3747515:6")
        self.assertEqual(ev.own_card("c571-003:6", "Latent"), "c571-003:3747515:6")

    def test_any_other_card_stays_as_named(self) -> None:
        for spec in ("pepi:2", "c571-003:7", "c571-003:999:6", "pepi:-1", "horizon"):
            with self.subTest(spec):
                self.assertEqual(ev.own_card(spec, "Latent"), spec)


class ResolveRootTest(unittest.TestCase):
    """`--root <name>` on an ssh box is the install beside the box's workspace; a missing one is refused by path."""

    def setUp(self) -> None:
        self.t = ev.Target("larg", "ssh", "pepi", 0, ssh="u@pepi", workspace="/var/local/u/hcrl_isaac_manager")
        self.probed: list[str] = []

    def probe(self, rc: int) -> mock._patch:
        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            self.probed.append(cmd[-1])
            return subprocess.CompletedProcess(cmd, rc)

        return mock.patch.object(ev.subprocess, "run", run)

    def test_a_bare_name_sits_beside_the_workspace_and_a_path_stays_as_given(self) -> None:
        with self.probe(0):
            self.assertEqual(ev.resolve_root(self.t, "isaac3-v300"), "/var/local/u/isaac3-v300")
            self.assertEqual(ev.resolve_root(self.t, "/opt/isaac3"), "/opt/isaac3")
        self.assertTrue(self.probed[0].startswith("[ -x /var/local/u/isaac3-v300/venv/bin/python ]"))
        self.assertTrue(self.probed[1].startswith("[ -x /opt/isaac3/venv/bin/python ]"))

    def test_a_kit_less_root_is_used_with_a_warning(self) -> None:
        with self.probe(4), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ev.resolve_root(self.t, "isaac3-v300"), "/var/local/u/isaac3-v300")
        self.assertIn("kit-less", err.getvalue())
        self.assertIn("site-packages/isaacsim/__init__.py", self.probed[0])

    def test_no_root_on_a_box_whose_ilab_is_not_isaac_lab_3_is_refused(self) -> None:
        pool = Pool("larg", "ssh", {"user": "u", "recorder_root": "/var/local/u/isaac3-v300"})
        with self.probe(1), self.assertRaises(SystemExit) as cm:
            ev.refuse_isaac_lab_2(self.t, pool)
        self.assertIn("pass --root", str(cm.exception.code))
        self.assertIn("recorder_root is /var/local/u/isaac3-v300", str(cm.exception.code))
        self.assertEqual(self.probed[-1], "[ -d /var/local/u/hcrl_isaac_manager/ilab/lib/python3.12 ]")
        with self.probe(0):
            ev.refuse_isaac_lab_2(self.t, pool)
        with self.probe(255):
            ev.refuse_isaac_lab_2(self.t, pool)  # unreachable: staging reports it

    def test_a_root_without_a_venv_is_refused_naming_the_path_tried(self) -> None:
        with self.probe(1), self.assertRaises(SystemExit) as cm:
            ev.resolve_root(self.t, "isaac3")
        self.assertIn("/var/local/u/isaac3/venv/bin/python", str(cm.exception.code))


class PollRunTest(unittest.TestCase):
    """A polled SLURM run: its stage files read by the real poll command, run locally."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        t = ev.Target(pool="c", kind="slurm", host="n1", gpu=0, ssh="u@login", job="1")
        self.stage = ev.Stage(t)
        self.stage.dir = str(self.dir)
        (self.dir / "heartbeat").touch()
        self.writes: list[Callable[[], None]] = []  # one stage change after each poll, as the runner would make

        def local(cmd: str, **kw: object) -> subprocess.CompletedProcess:
            res = subprocess.run(["bash", "-c", cmd], **kw)
            if self.writes:
                self.writes.pop(0)()
            return res

        mock.patch.object(self.stage, "_ssh", side_effect=local).start()
        mock.patch.object(ev, "POLL_S", 0.0).start()
        self.addCleanup(mock.patch.stopall)

    def append(self, text: str) -> Callable[[], None]:
        def write() -> None:
            with (self.dir / "log").open("a") as f:
                f.write(text)

        return write

    def end(self, rc: int) -> Callable[[], None]:
        return lambda: (self.dir / "status").write_text(f"{rc}\n") and None

    def poll(self, timeout: float = 0.0, stall: float = 0.0) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ev.poll_run(self.stage, timeout, stall)
        return rc, out.getvalue() + err.getvalue()

    def test_the_log_streams_once_in_order_and_the_status_ends_it(self) -> None:
        self.writes = [self.append("one\n"), lambda: None, self.append("two\n"), self.end(3)]
        rc, out = self.poll()
        self.assertEqual((rc, out), (3, "one\ntwo\n"))
        self.assertTrue(self.stage.dead)

    def test_a_traceback_split_across_polls_fails_an_exit_0(self) -> None:
        self.writes = [self.append("Traceback (most rec"), self.append("ent call last):\nboom\n"), self.end(0)]
        rc, out = self.poll()
        self.assertEqual(rc, 1)
        self.assertIn("printed a Python traceback", out)

    def test_a_runner_that_stopped_beating_ended_under_its_hold(self) -> None:
        mock.patch.object(ev, "BEAT_STALE_S", 0.0).start()  # an unchanged mtime, whatever the clocks say
        rc, out = self.poll()
        self.assertEqual(rc, 1)
        self.assertIn("heartbeat has not moved", out)

    def test_a_timeout_kills_the_run_and_reads_its_last_words(self) -> None:
        stopping = self.append("stopping\n")  # the runner's words as it stops, whichever poll the timeout follows

        def kill() -> bool:
            stopping()
            return True

        with mock.patch.object(self.stage, "kill", side_effect=kill) as kill:
            rc, out = self.poll(timeout=0.01)
        self.assertEqual(rc, ev.TIMED_OUT)
        kill.assert_called_once()
        self.assertIn("stopping\n[res] timed out", out)

    def test_a_character_split_across_polls_stays_whole(self) -> None:
        raw = "\u00e9t\u00e9\n".encode()

        def half(part: bytes) -> Callable[[], None]:
            def write() -> None:
                with (self.dir / "log").open("ab") as f:
                    f.write(part)

            return write

        self.writes = [half(raw[:1]), half(raw[1:]), self.end(0)]
        self.assertEqual(self.poll(), (0, "\u00e9t\u00e9\n"))

    def test_an_unreachable_login_gives_up_without_killing(self) -> None:
        mock.patch.object(self.stage, "_ssh", return_value=subprocess.CompletedProcess([], 255, b"", b"")).start()
        mock.patch.object(ev, "POLL_LOST_S", 0.0).start()
        with mock.patch.object(self.stage, "kill") as kill:
            rc, _ = self.poll()
        self.assertEqual(rc, 255)
        kill.assert_not_called()
        self.assertFalse(self.stage.dead, "the caller's cleanup still tries to stop it")


if __name__ == "__main__":
    unittest.main()
