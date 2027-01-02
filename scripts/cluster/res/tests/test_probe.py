"""Unit tests for the GPU probe parser (run all script tests: pls test-scripts)."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe
from inventory import Pool, free_disk_command
from probe import Card, Desktop, ProbeError, Proc, Report, _gres_gpus, parse_gpu_query, ray_card, short_cmd
from res import merge_duplicates, probe_all

CARDS = """\
0, GPU-a, NVIDIA A100 80GB PCIe, 18584, 81920, 97
1, GPU-b, NVIDIA A100 80GB PCIe, 0, 81920, 0
2, GPU-c, NVIDIA A100 80GB PCIe, 30000, 81920, 0
3, GPU-d, NVIDIA A100 80GB PCIe, 0, 81920, 0
4, GPU-e, NVIDIA A100 80GB PCIe, 600, 81920, 100
"""
APPS = """\
GPU-a, 351842, 18570
GPU-d, 777, 2048
"""
PS = """\
 351842 testusr  01:02:03 /isaac-sim/kit/python/bin/python3 scripts/train.py --task T1-Kick-v0 --headless
    777 other    5-01:00:00 python serve.py --task=Serve
"""


def output(
    cards: str = CARDS,
    apps: str = APPS,
    ps: str = PS,
    rc_cards: int = 0,
    rc_apps: int = 0,
    end: bool = True,
    cuda: str = "",
) -> str:
    text = f"@@CARDS\n{cards}@@APPS rc={rc_cards}\n{apps}@@PS rc={rc_apps}\n{ps}"
    return text + (f"@@CUDA\n{cuda}@@END\n" if end else "")


class ParseGpuQueryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cards = parse_gpu_query(output(), "larg", "mckennie")

    def test_states(self) -> None:
        self.assertEqual([c.state for c in self.cards], ["busy", "free", "held", "busy", "held"])

    def test_owner_and_command(self) -> None:
        proc = self.cards[0].procs[0]
        self.assertEqual(
            (proc.pid, proc.user, proc.elapsed, proc.cmd), (351842, "testusr", "01:02:03", "train.py T1-Kick-v0")
        )

    def test_a_card_cuda_hides_is_held_and_on_an_unmasked_pool_so_is_the_rest_of_the_host(self) -> None:
        all_listed = "GPU-a\nGPU-b\nGPU-c\nGPU-d\nGPU-e\n"
        for cuda in ("", all_listed):  # no list (no python3 or libcuda), or every card listed: nothing changes
            cards = parse_gpu_query(output(cuda=cuda), "larg", "pogba", unmasked=True)
            self.assertEqual([c.state for c in cards], ["busy", "free", "held", "busy", "held"])
        hides_b = "GPU-a\nGPU-c\nGPU-d\nGPU-e\n"
        cards = parse_gpu_query(output(cuda=hides_b), "larg", "pogba")
        self.assertEqual([c.state for c in cards], ["busy", "held", "held", "busy", "held"])
        self.assertIn("CUDA lists 4 of 5 cards (hides gpu1)", cards[1].note)
        self.assertEqual(cards[0].note, "", "a masked pool's other cards are unaffected")
        cards = parse_gpu_query(output(cuda=hides_b), "larg", "pogba", unmasked=True)
        self.assertEqual([c.state for c in cards], ["busy", "held", "held", "busy", "held"])
        self.assertIn("an unmasked run here fails at CUDA init", cards[0].note)
        self.assertTrue(all(c.unusable for c in cards), "no run starts on any card of that host, shared or not")
        cards = parse_gpu_query(output(cards="0, GPU-a, A40, 0, 46068, 0\n1, GPU-b, A40, 0, 46068, 0\n", apps="",
                                       ps="", cuda="GPU-a\n"), "larg", "pogba", unmasked=True)  # fmt: skip
        self.assertEqual([c.state for c in cards], ["held", "held"], "a free card beside a hidden one is not claimable")

    def test_memory_takes_process_total_when_card_reads_zero(self) -> None:
        self.assertEqual(self.cards[3].mem_used, 2048)

    def test_comma_in_model_name(self) -> None:
        cards = parse_gpu_query(output(cards="0, GPU-a, Weird, Name, 100, 81920, 0\n", apps=""), "p", "h")
        self.assertEqual((cards[0].model, cards[0].mem_used, cards[0].state), ("Weird, Name", 100, "free"))

    def test_login_banner_before_cards_is_ignored(self) -> None:
        cards = parse_gpu_query("Welcome to LARG\n" + output(), "p", "h")
        self.assertEqual(len(cards), 5)

    def test_unreported_memory_is_unknown_not_free(self) -> None:
        cards = parse_gpu_query(output(cards="0, GPU-a, A40, [N/A], 46068, [N/A]\n", apps=""), "p", "h")
        self.assertEqual(cards[0].state, "unknown")


class StrayContextTest(unittest.TestCase):
    """An unmasked process opens a small CUDA context on every card it sees; it runs only where its memory is."""

    A40 = """\
0, GPU-0, NVIDIA A40, 30500, 46068, 98
1, GPU-1, NVIDIA A40, 380, 46068, 0
2, GPU-2, NVIDIA A40, 366, 46068, 0
3, GPU-3, NVIDIA A40, 21000, 46068, 90
"""
    PS = """\
    100 testusr  02:00:00 python scripts/train.py --task T1-CubeLift-v0 --headless
    200 testusr  00:10:00 python scripts/train.py --task T1-Kick-v0 --headless
    300 testusr  00:00:05 python probe.py
"""

    def parse(self, apps: str) -> list[Card]:
        return parse_gpu_query(output(cards=self.A40, apps=apps, ps=self.PS), "larg", "pepi")

    def test_context_on_other_cards_is_not_busy(self) -> None:
        cards = self.parse("GPU-0, 100, 30100\nGPU-2, 100, 366\nGPU-3, 200, 20600\nGPU-1, 200, 380\n")
        self.assertEqual([c.state for c in cards], ["busy", "free", "free", "busy"])
        self.assertEqual(([p.pid for p in cards[0].procs], [p.pid for p in cards[3].procs]), ([100], [200]))
        self.assertEqual(cards[2].note, "CUDA context only: train.py T1-CubeLift-v0 (card 0)")
        self.assertEqual(cards[1].note, "CUDA context only: train.py T1-Kick-v0 (card 3)")

    def test_a_real_run_beside_a_stray_context_stays_busy(self) -> None:
        cards = self.parse("GPU-0, 100, 30100\nGPU-3, 100, 366\nGPU-3, 200, 20600\n")
        self.assertEqual(cards[3].state, "busy")
        self.assertEqual([p.pid for p in cards[3].procs], [200])

    def test_a_process_small_everywhere_stays_on_every_card(self) -> None:
        cards = self.parse("GPU-1, 300, 300\nGPU-2, 300, 300\n")
        self.assertEqual([c.state for c in cards[1:3]], ["busy", "busy"])
        self.assertEqual(cards[1].note, "")


class DesktopTest(unittest.TestCase):
    """A desktop pool's card: the login user's small non-pls processes are desktop apps, not runs."""

    CARD = "0, GPU-0, NVIDIA GeForce RTX 5070 Ti, {used}, 16303, {util}\n"
    PS = """\
    100 me       01:00:00 /opt/1Password/1password --type=gpu-process
    101 me       01:00:00 /usr/lib/claude-desktop/claude-desktop --type=gpu-process
    200 me       00:10:00 /scratch/me/hcrl_isaac_manager/ilab/bin/python /scratch/me/res-eval/code/x/eval.py
    300 other    00:10:00 /usr/bin/firefox
    400 me       00:10:00 python small_job.py --from /scratch/me/work
"""
    DESKTOP = Desktop("me", 2048, ("/scratch/me/", "res-eval"))

    def parse(self, apps: str, used: int = 900, util: int = 0, desktop: Desktop | None = DESKTOP) -> Card:
        text = output(cards=self.CARD.format(used=used, util=util), apps=apps, ps=self.PS)
        return parse_gpu_query(text, "desk", "box", desktop)[0]

    def test_small_own_apps_leave_the_card_free_with_a_note(self) -> None:
        card = self.parse("GPU-0, 100, 300\nGPU-0, 101, 250\n", used=1800)
        self.assertEqual((card.state, card.procs), ("free", []))
        self.assertEqual(card.note, "desktop: 1password, claude-desktop")

    def test_without_the_setting_the_same_apps_make_it_busy(self) -> None:
        self.assertEqual(self.parse("GPU-0, 100, 300\n", desktop=None).state, "busy")

    def test_a_big_own_process_is_busy(self) -> None:
        card = self.parse("GPU-0, 100, 3000\n", used=3100)
        self.assertEqual(([p.pid for p in card.procs], card.state), ([100], "busy"))

    def test_another_users_process_is_busy(self) -> None:
        self.assertEqual(self.parse("GPU-0, 300, 200\n").state, "busy")

    def test_a_pls_run_is_busy_however_small(self) -> None:
        for pid in (200, 400):  # a stage under res-eval, or a command naming the pool's scratch dir
            with self.subTest(pid=pid):
                self.assertEqual(self.parse(f"GPU-0, {pid}, 400\n").state, "busy")

    def test_high_utilization_alone_does_not_hold_a_desktop_card(self) -> None:
        self.assertEqual(self.parse("", used=900, util=60).state, "free")
        self.assertEqual(self.parse("", used=900, util=60, desktop=None).state, "held")

    def test_utilization_on_a_card_with_no_memory_in_use_leaves_it_free(self) -> None:
        card = self.parse("", used=0, util=100, desktop=None)
        self.assertEqual(card.state, "free", "no CUDA context: the reading is left over from an ended run")
        self.assertIn("100% utilization", card.note)
        self.assertEqual(self.parse("", used=1, util=100, desktop=None).state, "held", "a context holds memory")

    def test_memory_nobody_lists_still_holds_it(self) -> None:
        self.assertEqual(self.parse("GPU-0, 100, 300\n", used=12000).state, "held")

    def test_the_ssh_probe_reads_the_pool_settings(self) -> None:
        pool = Pool("desk", "ssh", {"hosts": ["box"], "user": "me", "scratch": "/scratch/me", "desktop": True})
        apps = "GPU-0, 100, 300\nGPU-0, 400, 300\n"
        text = output(cards=self.CARD.format(used=900, util=40), apps=apps, ps=self.PS)
        with mock.patch.object(probe, "_run", return_value=subprocess.CompletedProcess([], 0, text, "")):
            card = probe.probe_ssh_host(pool, "box").cards[0]
        self.assertEqual(([p.pid for p in card.procs], card.note), ([400], "desktop: 1password"))


class FullDiskTest(unittest.TestCase):
    """The ssh probe offers no card of a host whose scratch disk is below the pool's minimum."""

    def probe(self, disk: str, **settings: float) -> tuple[list[Card], str]:
        pool = Pool("lab", "ssh", {"hosts": ["box"], "user": "me", "scratch": "/scratch/me", **settings})
        done = subprocess.CompletedProcess([], 0, output() + disk, "")
        with mock.patch.object(probe, "_run", return_value=done) as run:
            report = probe_all([pool])[0]
        self.assertEqual(report.error, "")
        return report.cards, run.call_args.args[0][-1]

    def test_a_full_disk_holds_every_card_and_says_why(self) -> None:
        cards, _ = self.probe(f"@@DISK {2 * 1024**2}\n")
        self.assertEqual([c.state for c in cards], ["busy", "held", "held", "busy", "held"])
        self.assertTrue(all(c.unusable for c in cards), "no run starts beside a running one either")
        self.assertIn("2.0 GB free under /scratch/me, below min_free_disk_gb 5", cards[1].note)

    def test_enough_disk_or_no_reading_changes_nothing(self) -> None:
        for disk in (f"@@DISK {5 * 1024**2}\n", "@@DISK \n", ""):
            with self.subTest(disk=disk):
                cards, _ = self.probe(disk)
                self.assertEqual([c.state for c in cards], ["busy", "free", "held", "busy", "held"])
                self.assertFalse(any(c.unusable for c in cards))

    def test_the_pool_sets_the_minimum_and_zero_turns_it_off(self) -> None:
        cards, query = self.probe(f"@@DISK {20 * 1024**2}\n", min_free_disk_gb=25)
        self.assertTrue(cards[1].unusable)
        self.assertIn("@@DISK", query)
        _, query = self.probe("", min_free_disk_gb=0)
        self.assertNotIn("@@DISK", query)

    def test_the_command_reads_the_nearest_existing_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmd = free_disk_command(f"{tmp}/it's/not there")
            out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout
        self.assertGreater(int(out), 0)

    def test_a_hung_mount_gives_no_reading_in_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            slow = Path(tmp) / "dirname"
            slow.write_text("#!/bin/sh\nsleep 30\n")
            slow.chmod(0o755)
            cmd = free_disk_command(f"{tmp}/not there").replace("timeout -k 2 10", "timeout -k 1 1")
            env = {**os.environ, "PATH": f"{tmp}:{os.environ['PATH']}"}
            done = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=10, env=env)
        self.assertEqual(done.stdout, "")


class ParseFailureTest(unittest.TestCase):
    def assert_fails(self, text: str) -> None:
        with self.assertRaises(ProbeError):
            parse_gpu_query(text, "p", "h")

    def test_truncated_before_apps(self) -> None:
        self.assert_fails(CARDS)

    def test_missing_end_marker(self) -> None:
        self.assert_fails(output(end=False))

    def test_failed_process_query(self) -> None:
        self.assert_fails(output(apps="Unable to determine the device handle: Unknown Error\n", ps="", rc_apps=15))

    def test_failed_card_query(self) -> None:
        self.assert_fails(output(cards="NVIDIA-SMI has failed\n", apps="", ps="", rc_cards=9))

    def test_no_cards(self) -> None:
        self.assert_fails(output(cards="", apps="", ps=""))

    def test_garbage_process_line(self) -> None:
        self.assert_fails(output(apps="something odd\n"))

    def test_a_process_nvidia_smi_cannot_see_is_skipped(self) -> None:
        cards = parse_gpu_query(output(apps=APPS + "GPU-c, [N/A], [N/A]\n"), "larg", "pulisic")
        self.assertEqual([c.state for c in cards], ["busy", "free", "held", "busy", "held"])
        self.assertEqual(cards[2].procs, [])

    def test_process_on_unknown_card(self) -> None:
        self.assert_fails(output(apps="GPU-zzz, 5, 4000\n", ps=""))

    def test_repeated_marker(self) -> None:
        self.assert_fails(output().replace("@@PS rc=0", "@@APPS rc=1\n@@PS rc=0"))

    def test_a_job_wrapper_around_the_query_is_ignored(self) -> None:
        # TACC's srun prints its checks on the step's stdout and leaves the first marker mid-line
        text = (
            "--> Verifying valid jobname...OK\n--> Checking available allocation (XYZ67890)..."
            + output()
            + "OK\n--> Quotas are not currently enabled for filesystem /home1/x...OK\n"
        )
        cards = parse_gpu_query(text, "p", "h")
        self.assertEqual([c.state for c in cards], ["busy", "free", "held", "busy", "held"])


class RayCardTest(unittest.TestCase):
    GOOD = {
        "index": 0,
        "uuid": "GPU-r",
        "name": "RTX 5090",
        "memoryUsed": 545,
        "memoryTotal": 32607,
        "utilizationGpu": 0,
        "processesPids": [],
    }

    def test_idle_card_is_free(self) -> None:
        self.assertEqual(ray_card(dict(self.GOOD), "ray", "n").state, "free")

    def test_missing_or_none_readings_are_unknown(self) -> None:
        for key in ("memoryUsed", "utilizationGpu"):
            for value in (None, "absent"):
                g = dict(self.GOOD, processesPids=[{"pid": 7, "gpuMemoryUsage": 9000}])
                if value == "absent":
                    del g[key]
                else:
                    g[key] = value
                self.assertEqual(ray_card(g, "ray", "n").state, "unknown", (key, value))

    def test_renamed_keys_fail(self) -> None:
        with self.assertRaises(ProbeError):
            ray_card({"gpu_index": 0, "uuid": "GPU-r", "memory_used": 0}, "ray", "n")

    def test_malformed_process_list_is_unknown(self) -> None:
        for pids in ([1234], ["1234"], [{"gpuMemoryUsage": 10}], "1234"):
            self.assertEqual(ray_card(dict(self.GOOD, processesPids=pids), "ray", "n").state, "unknown", pids)

    def test_negative_reading_is_unknown(self) -> None:
        self.assertEqual(ray_card(dict(self.GOOD, memoryUsed=-5), "ray", "n").state, "unknown")

    def test_any_process_is_busy(self) -> None:
        g = dict(self.GOOD, processesPids=[{"pid": 1, "gpuMemoryUsage": 0}])
        self.assertEqual(ray_card(g, "ray", "n").state, "busy")


def _cards(state_a: str, state_b: str) -> tuple[Card, Card]:
    a = Card("local", "h", 0, "RTX", 400, 32000, 0, state_a, uuid="GPU-x", note="a", procs=[Proc(1, 10)])
    b = Card("ray", "h", 0, "RTX", 9000, 32000, 90, state_b, uuid="GPU-x", note="b", procs=[Proc(1, 10), Proc(2, 20)])
    return a, b


class MergeDuplicatesTest(unittest.TestCase):
    def test_keeps_the_more_cautious_state_in_both_orders(self) -> None:
        for first, second in (("free", "busy"), ("busy", "free")):
            a, b = _cards(first, second)
            reports = merge_duplicates([Report("local", "local", [a]), Report("ray", "ray", [b])])
            self.assertEqual([c.state for r in reports for c in r.cards], ["busy"])

    def test_merges_processes_once_and_both_notes(self) -> None:
        a, b = _cards("busy", "busy")
        card = merge_duplicates([Report("local", "local", [a]), Report("ray", "ray", [b])])[0].cards[0]
        self.assertEqual(([p.pid for p in card.procs], card.note), ([1, 2], "a; b"))

    def test_one_pools_full_disk_leaves_the_card_of_another_pool_alone(self) -> None:
        for full_first in (True, False):
            a, b = _cards("free", "free")
            (a if full_first else b).disk_full = "disk full"
            reports = merge_duplicates([Report("local", "local", [a]), Report("lab/h", "ssh", [b])])
            probe.hold_full_disks(reports)
            card = reports[0].cards[0]
            self.assertEqual(
                (card.state, card.unusable, card.hold_only), (("free", "held")[full_first], *[full_first] * 2)
            )

    def test_a_card_cuda_hides_is_unusable_in_every_pool(self) -> None:
        for state, hold_only in (("free", True), ("busy", False), ("held", False)):
            a, b = _cards(state, "held")
            b.unusable = b.hold_only = True
            card = merge_duplicates([Report("local", "local", [a]), Report("lab/h", "ssh", [b])])[0].cards[0]
            self.assertEqual((card.unusable, card.hold_only), (True, hold_only), state)
            self.assertEqual(card.state, "busy" if state == "busy" else "held")


@contextlib.contextmanager
def no_profiles() -> Iterator[None]:
    """Probe with an empty cluster config, so no profile names a partition."""
    with tempfile.TemporaryDirectory() as d, mock.patch.object(probe, "CLUSTER_CONFIG_DIR", Path(d)):
        yield


class SlurmUnseenCardsTest(unittest.TestCase):
    def test_unseen_allocated_cards_are_unknown(self) -> None:
        squeue = "42|gpuA40x4|acct|RUNNING|gpub001|1|10:00|N/A|gres/gpu:4|box\n"
        step = "@@CARDS\n0, GPU-a, A40, 0, 46068, 0\n@@APPS rc=0\n@@PS rc=0\n@@CUDA\n@@END\n"
        outputs = iter([squeue, step])
        saved = probe._run, probe._master_alive
        probe._master_alive = lambda login: True
        probe._run = lambda cmd, timeout: subprocess.CompletedProcess(cmd, 0, next(outputs), "")
        try:
            with no_profiles():
                reports = probe.probe_slurm_login(
                    "u@login.delta.x", [Pool("delta", "slurm", {"login": "u@login.delta.x"})]
                )
        finally:
            probe._run, probe._master_alive = saved
        self.assertEqual(len(reports[0].cards), 1)
        self.assertIn("saw 1 of 4 allocated cards", reports[1].error)


class SlurmAccountRetryTest(unittest.TestCase):
    def test_an_unknown_lowercase_project_is_retried_uppercased(self) -> None:
        """A job moved to an account no profile names: squeue gives abc12345, TACC only knows ABC12345."""
        squeue = "42|gpu-a100|abc12345|RUNNING|c571-003|1|10:00|N/A|gres/gpu:1|box\n"
        good = "@@CARDS\n0, GPU-a, A100, 0, 40960, 0\n@@APPS rc=0\n@@PS rc=0\n@@CUDA\n@@END\n"
        steps: list[str] = []

        def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
            if "squeue" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, squeue, "")
            steps.append(cmd[-1])
            out = (
                good if "-A ABC12345" in cmd[-1] else "ERROR: Unknown project abc12345 (in accounting_check_prod.pl)\n"
            )
            return subprocess.CompletedProcess(cmd, 0, out, "")

        saved = probe._run, probe._master_alive
        probe._master_alive, probe._run = (lambda login: True), run
        try:
            with no_profiles():
                reports = probe.probe_slurm_login(
                    "u@login.tacc.x", [Pool("amd-rtx", "slurm", {"login": "u@login.tacc.x"})]
                )
        finally:
            probe._run, probe._master_alive = saved
        self.assertEqual(len(reports[0].cards), 1)
        self.assertEqual(reports[1:], [])
        self.assertEqual([("-A abc12345" in s, "-A ABC12345" in s) for s in steps], [(True, False), (False, True)])


class PartialReportTest(unittest.TestCase):
    def slurm(self, squeue: str) -> list[Report]:
        saved = probe._run, probe._master_alive
        probe._master_alive = lambda login: True
        probe._run = lambda cmd, timeout: subprocess.CompletedProcess(cmd, 0, squeue, "")
        try:
            with no_profiles():
                return probe.probe_slurm_login(
                    "u@login.delta.x", [Pool("delta", "slurm", {"login": "u@login.delta.x"})]
                )
        finally:
            probe._run, probe._master_alive = saved

    def test_unparsable_squeue_line_marks_the_report_partial(self) -> None:
        self.assertTrue(self.slurm("Welcome to Delta\n")[0].partial)

    def test_a_truncated_squeue_releases_no_lease_on_the_login(self) -> None:
        """A garbled line after a parsed one could be any partition's job: every report of the login is partial."""
        import leases as ls

        reports = self.slurm("43|gpuA40x4|acct|PENDING|(Priority)|1|1:00|N/A|gres/gpu:1|b\n42|gpuA40x4|ac\n")
        self.assertEqual([r.partial for r in reports], [True])
        gone = Card("delta", "gpub001", 0, "A40", 0, 46068, 0, "free", job="42", uuid="GPU-gone")
        lease = ls.new_lease(gone, Report("delta (gpuA40x4)", "slurm", owner="u"), "s", "", 0)
        self.assertEqual(ls.reconcile([lease], reports, now=1e6, idle_min=30), [])
        self.assertEqual(ls.reconcile([lease], reports, now=1e6 + 31 * 60, idle_min=30), [])

    def test_completing_job_is_an_unknown_sub_report(self) -> None:
        reports = self.slurm("42|gpuA40x4|acct|COMPLETING|gpub001|1|0:00|N/A|gres/gpu:4|box\n")
        self.assertEqual([(r.pool, bool(r.error)) for r in reports[1:]], [("delta (gpuA40x4) job 42", True)])

    def ray(self, nodes: dict, jobs: list) -> Report:
        class Resp:
            def __init__(self, body: object) -> None:
                self.body = json.dumps(body).encode()

            def __enter__(self) -> io.BytesIO:
                return io.BytesIO(self.body)

            def __exit__(self, *exc: object) -> None:
                return None

        saved = probe.urllib.request.urlopen
        probe.urllib.request.urlopen = lambda url, timeout: Resp(nodes if "nodes" in url else jobs)
        try:
            return probe.probe_ray(Pool("ray", "ray", {"address": "http://x"}))[0]
        finally:
            probe.urllib.request.urlopen = saved

    def test_a_card_reading_idle_under_a_running_job_is_busy(self) -> None:
        gpu = {
            "index": 0,
            "uuid": "GPU-r",
            "name": "RTX 5090",
            "memoryUsed": 545,
            "memoryTotal": 32607,
            "utilizationGpu": 0,
            "processesPids": [],
        }
        node = {"hostname": "w1.x", "ip": "10.0.0.5", "raylet": {"state": "ALIVE"}, "gpus": [gpu]}
        nodes = {"data": {"summary": [node]}}
        running = {
            "submission_id": "raysubmit_a",
            "status": "RUNNING",
            "entrypoint": "python x.py",
            "driver_info": {"node_ip_address": "10.0.0.5"},
        }
        rep = self.ray(nodes, [running])
        self.assertEqual((rep.cards[0].state, rep.cards[0].note), ("busy", "Ray job raysubmit_a runs on this node"))
        done = dict(running, status="SUCCEEDED")
        self.assertEqual(self.ray(nodes, [done]).cards[0].state, "free")
        elsewhere = dict(running, driver_info={"node_ip_address": "10.0.0.9"})
        self.assertEqual(self.ray(nodes, [elsewhere]).cards[0].state, "free")
        guard = dict(running, entrypoint="/opt/isaaclab-venv/bin/python /home/ray_guard/gpu_guard.py")
        rep = self.ray(nodes, [guard])
        self.assertEqual((rep.cards[0].state, rep.notes), ("free", []))

    def test_non_alive_ray_node_marks_the_report_partial(self) -> None:
        nodes = {"data": {"summary": [{"hostname": "n1", "raylet": {"state": "DEAD"}, "gpus": []}]}}

        class Resp:
            def __init__(self, body: object) -> None:
                self.body = json.dumps(body).encode()

            def __enter__(self) -> io.BytesIO:
                return io.BytesIO(self.body)

            def __exit__(self, *exc: object) -> None:
                return None

        saved = probe.urllib.request.urlopen
        probe.urllib.request.urlopen = lambda url, timeout: Resp(nodes if "nodes" in url else [])
        try:
            rep = probe.probe_ray(Pool("ray", "ray", {"address": "http://x"}))[0]
        finally:
            probe.urllib.request.urlopen = saved
        self.assertTrue(rep.partial)


class HelpersTest(unittest.TestCase):
    def test_short_cmd(self) -> None:
        self.assertEqual(short_cmd("bash run.sh"), "bash")
        self.assertEqual(short_cmd("python x.py --task=Foo-v0"), "x.py Foo-v0")

    def test_gres_gpus(self) -> None:
        self.assertEqual([_gres_gpus(g) for g in ("gres/gpu:4", "gpu:a40:2", "N/A")], [4, 2, None])


if __name__ == "__main__":
    unittest.main()


class ProfileAccountsTest(unittest.TestCase):
    def test_squeue_accounts_map_back_to_the_profiles_spelling(self) -> None:
        """squeue lowercases the account (abc12345); the overlap step needs the profile's (ABC12345)."""
        import tempfile
        from unittest import mock

        cfg = Path(tempfile.mkdtemp())
        (cfg / "horizon").mkdir()
        (cfg / "horizon" / "submit_job_slurm.sh").write_text("#!/bin/bash\n#SBATCH -p debug\n#SBATCH -A ABC12345\n")
        (cfg / "delta").mkdir()
        (cfg / "delta" / "submit_job_slurm.sh").write_text("#SBATCH --account=bggq-delta-gpu\n")
        pools = [Pool("horizon", "slurm", {}), Pool("delta", "slurm", {}), Pool("noprofile", "slurm", {})]
        with mock.patch.object(probe, "CLUSTER_CONFIG_DIR", cfg):
            spelling = probe.profile_accounts(pools)
        self.assertEqual(spelling.get("abc12345"), "ABC12345")
        self.assertEqual(spelling.get("bggq-delta-gpu"), "bggq-delta-gpu")
        self.assertNotIn("otherproj", spelling)


class SlurmByPartitionTest(unittest.TestCase):
    def test_jobs_are_reported_per_partition_named_by_the_profiles_submitting_there(self) -> None:
        cfg = Path(tempfile.mkdtemp())
        for name, part in (("amd-rtx", "amd-rtx"), ("stampede", "amd-rtx"), ("rtx-small", "rtx-small")):
            (cfg / name).mkdir()
            (cfg / name / "submit_job_slurm.sh").write_text(f"#!/bin/bash\n#SBATCH -p {part}\n#SBATCH -A X\n")
        squeue = "42|rtx-small|x|RUNNING|c1|1|10:00|N/A|gres/gpu:1|a\n43|amd-rtx|x|PENDING|(Priority)|1|1:00|N/A|gres/gpu:2|b\n"
        step = "@@CARDS\n0, GPU-a, RTX, 0, 98304, 0\n@@APPS rc=0\n@@PS rc=0\n@@CUDA\n@@END\n"
        outputs = iter([squeue, step])
        saved = probe._run, probe._master_alive
        probe._master_alive = lambda login: True
        probe._run = lambda cmd, timeout: subprocess.CompletedProcess(cmd, 0, next(outputs), "")
        pools = [Pool(n, "slurm", {"login": "u@login.stampede3.x"}) for n in ("amd-rtx", "rtx-small", "stampede")]
        try:
            with mock.patch.object(probe, "CLUSTER_CONFIG_DIR", cfg):
                reports = probe.probe_slurm_login("u@login.stampede3.x", pools)
        finally:
            probe._run, probe._master_alive = saved
        got = {r.pool: (len(r.cards), bool(r.notes)) for r in reports}
        self.assertEqual(got, {"stampede3 (amd-rtx, stampede)": (0, True), "stampede3 (rtx-small)": (1, False)})
