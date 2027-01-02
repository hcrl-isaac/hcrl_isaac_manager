"""Unit tests for card leases (run all script tests: pls test-scripts). Every test uses a temporary store."""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

RES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RES))
import leases as ls
import res
from inventory import Pool
from probe import Card, Proc, Report, hold_full_disks

T0 = 1_000_000.0
MIN = 60.0


def card(host: str = "mckennie", index: int = 1, state: str = "free", user: str = "me", job: str = "") -> Card:
    procs = [Proc(1, 4000, user)] if state == "busy" else []
    used = 4000 if state in ("busy", "held") else 0
    return Card(
        "larg", host, index, "A100", used, 81920, 0, state, job=job, uuid=f"GPU-{host}-{job}-{index}", procs=procs
    )


def report(*cards: Card, label: str = "larg/mckennie", error: str = "") -> Report:
    return Report(label, "ssh", list(cards), error=error, owner="me")


def lease_on(c: Card, **kw: object) -> ls.Lease:
    lease = ls.new_lease(c, report(c), "s", "", 0)
    lease.created = T0
    for key, val in kw.items():
        setattr(lease, key, val)
    return lease


class TempStore(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.saved = ls.STORE
        ls.STORE = Path(self.dir.name) / "leases.json"

    def tearDown(self) -> None:
        ls.STORE = self.saved
        self.dir.cleanup()


class ReconcileTest(unittest.TestCase):
    def run_at(self, lease: ls.Lease, rep: list[Report], minute: float) -> list:
        self.leases = [lease] if not hasattr(self, "leases") else self.leases
        return ls.reconcile(self.leases, rep, now=T0 + minute * MIN, grace_min=30, idle_min=30)

    def test_a_hold_that_is_not_use_does_not_keep_an_idle_lease(self) -> None:
        for util in (0, 30):
            with self.subTest(util=util):
                c = card()
                c.util, c.disk_full = util, "disk full"
                hold_full_disks([report(c)])
                self.leases = [lease_on(c)]
                self.assertEqual(self.leases[0].last_active, 0)
                self.assertEqual(self.run_at(None, [report(c)], 5), [])
                self.assertEqual([x.key for x, _ in self.run_at(None, [report(c)], 65)], [ls.card_key(c)])

    def test_activity_renews_and_clears_idle(self) -> None:
        c = card(state="busy")
        self.leases = [lease_on(c, idle_since=T0)]
        self.assertEqual(self.run_at(None, [report(c)], 5), [])
        self.assertEqual((self.leases[0].last_active, self.leases[0].idle_since), (T0 + 5 * MIN, 0.0))

    def test_a_live_detached_run_keeps_an_idle_card_leased(self) -> None:
        c = card()
        lease = lease_on(c, stage="/s/a", stages=["/s/a"])
        for minute in (0, 40, 600):
            self.assertEqual(ls.reconcile([lease], [report(c)], now=T0 + minute * MIN, alive={lease.id}), [])
        self.assertEqual(lease.idle_since, 0.0)
        self.assertEqual(ls.reconcile([lease], [report(c)], now=T0 + 601 * MIN), [])  # its run ended: idle starts
        self.assertEqual(len(ls.reconcile([lease], [report(c)], now=T0 + 640 * MIN)), 1)

    def test_a_live_batch_keeps_a_lease_waiting_for_a_launch_slot(self) -> None:
        c = card()
        batch = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--jobs", "j.json"])
        self.addCleanup(batch.wait)
        self.addCleanup(batch.kill)
        lease = lease_on(c, batch_pid=batch.pid)
        deadline = time.monotonic() + 10
        while not ls.batch_live(lease) and time.monotonic() < deadline:  # /proc shows its arguments a moment later
            time.sleep(0.01)
        for minute in (0, 40, 600):
            self.assertEqual(ls.reconcile([lease], [report(c)], now=T0 + minute * MIN), [])
        batch.kill()
        batch.wait()
        self.assertEqual(ls.reconcile([lease], [report(c)], now=T0 + 601 * MIN), [])  # the batch ended: idle starts
        self.assertEqual(len(ls.reconcile([lease], [report(c)], now=T0 + 640 * MIN)), 1)

    def test_live_runs_reads_detached_card_leases_on_ssh_boxes(self) -> None:
        live, done, slurm = (lease_on(card(index=i), stage=f"/s/{i}", stages=[f"/s/{i}"]) for i in (1, 2, 3))
        slurm.job = "77"
        plain = lease_on(card(index=0))
        with (
            mock.patch.object(ls, "locked_store", return_value=contextlib.nullcontext([live, done, slurm, plain])),
            mock.patch.object(res, "stage_run_states", return_value={"larg/mckennie": {"/s/2"}}) as states,
        ):
            ended, alive, unread = res.live_runs([])
        self.assertEqual([x.id for x in states.call_args.args[0]], [live.id, done.id])
        self.assertEqual((ended, alive), ({"larg/mckennie": {"/s/2"}}, {live.id}))
        self.assertEqual(unread, {slurm.id}, "no pool to read its cluster with")
        with (
            mock.patch.object(ls, "locked_store", return_value=contextlib.nullcontext([live, plain])),
            mock.patch.object(res, "stage_run_states", return_value={}),
        ):
            self.assertEqual(res.live_runs([]), ({}, set(), {live.id}), "a box that could not be read")

    def test_unknown_card_leaves_the_lease_alone(self) -> None:
        c = card()
        self.leases = [lease_on(c, idle_since=T0)]
        unknown = card(state="unknown")
        self.assertEqual(self.run_at(None, [report(unknown)], 500), [])
        self.assertEqual(self.leases[0].idle_since, T0)

    def test_errored_report_leaves_the_lease_alone(self) -> None:
        c = card()
        self.leases = [lease_on(c, idle_since=T0)]
        self.assertEqual(self.run_at(None, [report(error="unreachable")], 500), [])

    def test_vanished_card_needs_two_complete_probes_a_window_apart(self) -> None:
        self.leases = [lease_on(card())]
        self.assertEqual(self.run_at(None, [report(card(index=3))], 1), [])
        self.assertEqual(self.run_at(None, [report(card(index=3))], 30), [])
        released = self.run_at(None, [report(card(index=3))], 31)
        self.assertEqual([why for _, why in released], ["card no longer exists"])

    def test_a_combined_slurm_label_follows_its_card_to_the_partition_report(self) -> None:
        c = card(state="busy", job="7")
        self.leases = [lease_on(c, report="stampede3 (amd-rtx, rtx-small)")]
        self.run_at(None, [report(c, label="stampede3 (rtx-small)"), report(label="stampede3 (amd-rtx)")], 5)
        self.assertEqual(self.leases[0].report, "stampede3 (rtx-small)")

    def test_a_combined_slurm_label_whose_card_is_gone_is_still_released(self) -> None:
        self.leases = [lease_on(card(job="7"), report="stampede3 (amd-rtx, rtx-small)")]
        reps = [report(label="stampede3 (rtx-small)"), report(label="stampede3 (amd-rtx)")]
        self.assertEqual(self.run_at(None, reps, 1), [])
        self.assertEqual([why for _, why in self.run_at(None, reps, 31)], ["card no longer exists"])

    def test_a_combined_label_is_kept_while_a_site_report_failed(self) -> None:
        self.leases = [lease_on(card(job="7"), report="stampede3 (amd-rtx, rtx-small)")]
        reps = [report(label="stampede3 (rtx-small)"), report(label="stampede3 (amd-rtx)", error="ssh down")]
        self.run_at(None, reps, 1)
        self.assertEqual(self.run_at(None, reps, 31), [])

    def test_reappearing_card_resets_the_vanish_clock(self) -> None:
        self.leases = [lease_on(card())]
        self.run_at(None, [report(card(index=3))], 1)
        self.run_at(None, [report(card())], 2)
        self.assertEqual(self.run_at(None, [report(card(index=3))], 40), [])

    def test_partial_report_proves_nothing_missing(self) -> None:
        self.leases = [lease_on(card())]
        partial = report(card(index=3))
        partial.partial = True
        for minute in (1, 100, 200):
            self.assertEqual(self.run_at(None, [partial], minute), [])

    def test_non_running_slurm_job_proves_nothing_missing(self) -> None:
        c = card(job="42")
        self.leases = [ls.new_lease(c, Report("delta (delta)", "slurm", [c]), "s", "", 0)]
        reports = [Report("delta (delta)", "slurm"), Report("delta (delta) job 42", "slurm", error="job is COMPLETING")]
        for minute in (1, 100):
            self.assertEqual(self.run_at(None, reports, minute), [])

    def test_a_lease_of_an_ended_job_goes_when_a_new_job_holds_the_same_card(self) -> None:
        old, new = card(job="3657685"), card(state="busy", job="3670182")
        old.uuid = new.uuid = "GPU-same-physical-card"  # the UUID survives the job
        self.leases = [lease_on(old, last_active=T0)]
        released = self.run_at(None, [report(new, label="stampede3 (amd-rtx)")], 1)
        self.assertEqual([why for _, why in released], ["job 3657685 ended (the card is job 3670182's now)"])

    def test_a_lease_of_the_running_job_is_kept(self) -> None:
        c = card(state="busy", job="3670182")
        self.leases = [lease_on(c, last_active=T0)]
        self.assertEqual(self.run_at(None, [report(c, label="stampede3 (amd-rtx)")], 1), [])

    def test_unattributed_process_does_not_hide_a_squatter(self) -> None:
        c = card(state="busy", user="squatter")
        c.procs.append(Proc(9, 100, "?"))
        self.leases = [lease_on(c, last_active=T0)]
        self.run_at(None, [report(c)], 1)
        self.assertTrue(self.leases[0].conflict)

    def test_vanished_slurm_card_kept_while_its_job_is_uncertain(self) -> None:
        c = card(job="42")
        lease = ls.new_lease(c, Report("delta (delta)", "slurm", [c]), "s", "", 0)
        self.leases = [lease]
        reports = [Report("delta (delta)", "slurm"), Report("delta (delta) job 42", "slurm", error="saw 1 of 4")]
        self.assertEqual(self.run_at(None, reports, 1), [])

    def test_sparse_sampling_needs_two_idle_observations_a_window_apart(self) -> None:
        c_busy, c_free = card(state="busy"), card()
        self.leases = [lease_on(c_busy)]
        self.run_at(None, [report(c_busy)], 1)
        self.assertEqual(self.run_at(None, [report(c_free)], 179), [])  # first idle observation
        self.assertEqual(self.run_at(None, [report(c_free)], 179 + 29), [])
        released = self.run_at(None, [report(c_free)], 179 + 30)
        self.assertEqual([why for _, why in released], ["idle for 30 min"])

    def test_unused_lease_uses_the_grace_window(self) -> None:
        c = card()
        self.leases = [lease_on(c)]
        self.run_at(None, [report(c)], 26)
        self.assertEqual(len(self.run_at(None, [report(c)], 26 + 30)), 1)

    def test_someone_elses_process_does_not_renew(self) -> None:
        c = card(state="busy", user="squatter")
        self.leases = [lease_on(c, last_active=T0)]
        self.run_at(None, [report(c)], 1)
        self.assertTrue(self.leases[0].conflict)
        self.assertEqual(self.leases[0].last_active, T0)
        self.assertEqual(len(self.run_at(None, [report(c)], 31)), 1)

    def test_retained_memory_without_process_does_not_renew(self) -> None:
        c = card(state="held")
        self.leases = [lease_on(c, last_active=T0)]
        self.run_at(None, [report(c)], 1)
        self.assertEqual(self.leases[0].last_active, T0)

    def test_time_box_ends_even_when_active(self) -> None:
        c = card(state="busy")
        self.leases = [lease_on(c, expires=T0 + 100)]
        self.assertEqual(len(self.run_at(None, [report(c)], 2)), 1)


class StoreTest(TempStore):
    def test_roundtrip_and_unknown_fields_ignored(self) -> None:
        with ls.locked_store() as leases:
            leases.append(lease_on(card()))
        data = json.loads(ls.STORE.read_text())
        data[0]["future_field"] = 1
        ls.STORE.write_text(json.dumps(data))
        with ls.locked_store() as leases:
            self.assertEqual([x.card for x in leases], ["mckennie:1"])

    def test_corrupt_store_is_moved_aside(self) -> None:
        for bad in ("", "{not json", "{}", '[{"id": "x"}]'):
            ls.STORE.write_text(bad)
            with self.assertRaises(ls.LeaseStoreError), ls.locked_store():
                pass
            self.assertFalse(ls.STORE.exists())

    def test_no_write_when_nothing_changed(self) -> None:
        with ls.locked_store() as leases:
            leases.append(lease_on(card()))
        mtime = ls.STORE.stat().st_mtime_ns
        with ls.locked_store():
            pass
        self.assertEqual(ls.STORE.stat().st_mtime_ns, mtime)

    def test_lock_timeout(self) -> None:
        saved, ls.LOCK_WAIT_S = ls.LOCK_WAIT_S, 0.2
        try:
            with ls.locked_store(), self.assertRaises(ls.LeaseStoreError), ls.locked_store():
                pass
        finally:
            ls.LOCK_WAIT_S = saved

    def test_concurrent_writers_lose_nothing(self) -> None:
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; import leases as ls\n"
            "ls.STORE = Path(sys.argv[2])\n"
            "for i in range(25):\n"
            "    with ls.locked_store() as leases:\n"
            "        leases.append(ls.Lease(id=f'{sys.argv[3]}{i}', key='k', card='c', report='r', holder='h'))\n"
        )
        procs = [subprocess.Popen([sys.executable, "-c", code, str(RES), str(ls.STORE), f"p{n}-"]) for n in range(4)]
        self.assertEqual([p.wait() for p in procs], [0, 0, 0, 0])
        with ls.locked_store() as leases:
            self.assertEqual(len({x.id for x in leases}), 100)

    def test_wrong_types_and_bad_bytes_are_moved_aside(self) -> None:
        good = json.loads(json.dumps([vars(lease_on(card()))]))
        for patch in ({"created": "yesterday"}, {"created": None}, {"conflict": 1}, {"holder": 5}):
            ls.STORE.write_text(json.dumps([dict(good[0], **patch)]))
            with self.assertRaises(ls.LeaseStoreError), ls.locked_store():
                pass
            self.assertFalse(ls.STORE.exists(), patch)
        ls.STORE.write_bytes(b"\xff\xfe[")
        with self.assertRaises(ls.LeaseStoreError), ls.locked_store():
            pass
        self.assertEqual(len(list(ls.STORE.parent.glob("leases.json.corrupt-*"))), 5)

    def test_unwritable_store_is_a_store_error(self) -> None:
        ls.STORE = Path(self.dir.name) / "ro" / "leases.json"
        ls.STORE.parent.mkdir()
        ls.STORE.parent.chmod(0o500)
        try:
            with self.assertRaises(ls.LeaseStoreError), ls.locked_store():
                pass
        finally:
            ls.STORE.parent.chmod(0o700)

    def test_parse_duration(self) -> None:
        self.assertEqual([ls.parse_duration(x) for x in ("90s", "30m", "2h", "1d", "5")], [90, 1800, 7200, 86400, 300])
        for bad in ("abc", "-5m", "0", ""):
            with self.assertRaises(ValueError):
                ls.parse_duration(bad)


class CommandBase(TempStore):
    def setUp(self) -> None:
        super().setUp()
        self.saved_probe = res.probe_all
        self.cards = [card(index=0), card(index=1), card(index=2, state="busy")]
        res.probe_all = lambda pools: [report(*self.cards)]
        self.pools = [Pool("larg-a100", "ssh", {})]

    def tearDown(self) -> None:
        res.probe_all = self.saved_probe
        super().tearDown()

    def claim(self, *cards: str, **kw: object) -> None:
        args = {
            "cards": list(cards),
            "any": False,
            "count": 1,
            "min_free_gb": 0,
            "pool": None,
            "holder": "s",
            "note": "",
            "for_": 0.0,
        }
        args.update(kw)
        res.cmd_claim(argparse.Namespace(**args), self.pools)

    def stored(self) -> list[str]:
        with ls.locked_store() as leases:
            return sorted(x.card for x in leases)


class CommandTest(CommandBase):
    def test_duplicate_names_give_one_lease(self) -> None:
        self.claim("mckennie:0", "mckennie:0")
        self.assertEqual(self.stored(), ["mckennie:0"])

    def test_all_or_nothing(self) -> None:
        with self.assertRaises(SystemExit):
            self.claim("mckennie:0", "mckennie:2")
        self.assertEqual(self.stored(), [])

    def test_ambiguous_slurm_card_is_refused(self) -> None:
        self.cards = [card(host="gpub1", index=0, job="1"), card(host="gpub1", index=0, job="2")]
        with self.assertRaises(SystemExit):
            self.claim("gpub1:0")
        self.claim("gpub1:2:0")
        self.assertEqual(self.stored(), ["gpub1:0 (job 2)"])

    def test_any_respects_count(self) -> None:
        self.claim(any=True, count=2)
        self.assertEqual(self.stored(), ["mckennie:0", "mckennie:1"])
        with self.assertRaises(SystemExit):
            self.claim(any=True, count=1)

    def test_bad_count_and_duration_rejected_by_the_parser(self) -> None:
        saved = sys.argv
        bad = (["--any", "--count=0"], ["--any", "--count=-1"], ["a:0", "--for=-5m"], ["a:0", "--for=abc"])
        try:
            for argv in bad:
                sys.argv = ["res", "claim", *argv, "--holder", "s"]
                with self.assertRaises(SystemExit) as ctx:
                    res.main()
                self.assertEqual(ctx.exception.code, 2, argv)
        finally:
            sys.argv = saved
        self.assertEqual(self.stored(), [])

    def test_refused_claim_still_persists_releases(self) -> None:
        with ls.locked_store() as leases:
            leases.append(lease_on(card(index=0), expires=T0))  # time box long over
        with self.assertRaises(SystemExit):
            self.claim("mckennie:2")  # busy card: refused
        self.assertEqual(self.stored(), [])

    def _probes(self, *rounds: list) -> list[int]:
        """Each probe returns the next round's cards (the last repeats); returns a probe counter."""
        calls = [0]

        def probe(pools: list) -> list:
            cards = rounds[min(calls[0], len(rounds) - 1)]
            calls[0] += 1
            return [report(*cards)]

        res.probe_all = probe
        return calls

    def test_wait_leases_the_card_once_it_frees(self) -> None:
        calls = self._probes([card(index=2, state="busy")], [card(index=2, state="busy")], [card(index=2)])
        with mock.patch.object(res, "WAIT_POLL_S", 0.01), contextlib.redirect_stderr(io.StringIO()) as err:
            self.claim("mckennie:2", wait=0.0)
        self.assertEqual(self.stored(), ["mckennie:2"])
        self.assertEqual(calls[0], 3)
        self.assertEqual(err.getvalue().count("waiting for one to free"), 1, "it says so once, not every poll")

    def test_a_wait_on_named_cards_probes_only_their_pools(self) -> None:
        """Retries for named cards probe the pools those cards were found in, not every login and box."""
        self.pools = [Pool("larg-a100", "ssh", {}), Pool("delta", "slurm", {}), Pool("horizon", "slurm", {})]
        rounds = [[card(index=2, state="busy")], [card(index=2)]]
        probed = []

        def probe(pools: list) -> list:
            probed.append(sorted(p.name for p in pools))
            return [report(*rounds[min(len(probed) - 1, 1)], label="larg-a100/mckennie")]

        res.probe_all = probe
        with mock.patch.object(res, "WAIT_POLL_S", 0.01), contextlib.redirect_stderr(io.StringIO()):
            self.claim("mckennie:2", wait=0.0)
        self.assertEqual(probed[0], ["delta", "horizon", "larg-a100"])
        self.assertEqual(probed[1], ["larg-a100"])

    def test_report_labels_name_their_pools(self) -> None:
        self.assertEqual(res._report_pools("larg-a100/mckennie"), {"larg-a100"})
        self.assertEqual(
            res._report_pools("stampede3 (amd-rtx, rtx-small, stampede)"), {"amd-rtx", "rtx-small", "stampede"}
        )

    def test_wait_takes_the_first_free_any_match(self) -> None:
        self._probes([card(index=0, state="busy")], [card(index=0), card(index=1)])
        with mock.patch.object(res, "WAIT_POLL_S", 0.01), contextlib.redirect_stderr(io.StringIO()):
            self.claim(any=True, wait=0.0)
        self.assertEqual(len(self.stored()), 1)

    def test_wait_gives_up_at_its_limit(self) -> None:
        self._probes([card(index=2, state="busy")])
        with (
            mock.patch.object(res, "WAIT_POLL_S", 0.05),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            self.claim("mckennie:2", wait=0.12)
        self.assertIn("gave up waiting", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_without_wait_a_taken_card_is_refused_at_once(self) -> None:
        calls = self._probes([card(index=2, state="busy")])
        with self.assertRaises(SystemExit):
            self.claim("mckennie:2")
        self.assertEqual(calls[0], 1)

    def test_wait_never_retries_a_card_that_does_not_exist(self) -> None:
        calls = self._probes([card(index=0)])
        with mock.patch.object(res, "WAIT_POLL_S", 0.01), self.assertRaises(SystemExit) as ctx:
            self.claim("nosuch:0", wait=0.0)
        self.assertIn("not found", str(ctx.exception.code))
        self.assertEqual(calls[0], 1)

    def test_any_packs_onto_hosts_already_in_use(self) -> None:
        self.cards = [card(host="solo", index=0), card(index=0), card(index=1, state="busy")]
        self.claim(any=True, count=1)
        self.assertEqual(self.stored(), ["mckennie:0"])

    def test_a_multi_gpu_claim_takes_its_cards_from_one_named_node(self) -> None:
        self.cards = [
            card(host="gpub1", index=0, job="7"),
            card(host="gpub2", index=0, job="8"),
            card(host="gpub2", index=1, job="8"),
            card(host="gpub2", index=2, job="8", state="busy"),
        ]
        self.claim(any=True, count=2, within="gpub2:8", one_host=True)
        self.assertEqual(sorted(self.stored()), ["gpub2:0 (job 8)", "gpub2:1 (job 8)"])

    def test_a_multi_gpu_claim_is_refused_when_no_node_has_enough_free_cards(self) -> None:
        self.cards = [card(host="gpub1", index=0, job="7"), card(host="gpub2", index=0, job="8")]
        with self.assertRaises(SystemExit) as ctx:
            self.claim(any=True, count=2, one_host=True)
        self.assertIn("no node has 2 free cards", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_a_multi_gpu_claim_runs_on_the_holders_own_idle_leases_there(self) -> None:
        node = [card(host="gpub2", index=i, job="8") for i in range(3)]
        self.cards = node
        for i in range(3):
            self.claim(f"gpub2:8:{i}", holder="t")
        self.transfer(*(f"gpub2:8:{i}" for i in range(3)), holder="t", to="s")
        before = {x.id for x in self.leases()}
        args = argparse.Namespace(
            cards=[], any=True, count=3, within="gpub2:8", one_host=True, min_free_gb=0, pool=None,
            holder="s", note="", for_=0.0,
        )  # fmt: skip
        taken, _ = res.claim(args, self.pools)
        self.assertEqual({lease.id for lease, _, _ in taken}, before, "no new lease: the transferred ones are used")
        self.assertEqual(args.reused, before)
        self.assertEqual(len(self.leases()), 3)

    def test_a_multi_gpu_claim_takes_the_holders_idle_leases_before_lower_free_cards(self) -> None:
        self.cards = [card(host="gpub2", index=i, job="8") for i in range(4)]
        for i in (1, 2):  # e.g. a move's target cards, claimed before the run there stopped
            self.claim(f"gpub2:8:{i}", holder="s")
        mine = {x.id for x in self.leases()}
        args = argparse.Namespace(
            cards=[], any=True, count=2, within="gpub2:8", one_host=True, min_free_gb=0, pool=None,
            holder="s", note="", for_=0.0,
        )  # fmt: skip
        taken, _ = res.claim(args, self.pools)
        self.assertEqual({lease.id for lease, _, _ in taken}, mine, "cards 1-2, not free card 0 plus one of them")
        self.assertEqual(len(self.leases()), 2, "no idle lease is left behind")

    def test_a_multi_gpu_claim_skips_own_leases_whose_run_is_still_booting(self) -> None:
        self.cards = [card(host="gpub2", index=i, job="8") for i in range(2)]  # free: the run has not shown yet
        for i in range(2):
            self.claim(f"gpub2:8:{i}")
        runner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "evaluate.py"])
        try:
            with ls.locked_store() as leases:
                for x in leases:
                    x.runner_pid = runner.pid
            with self.assertRaises(SystemExit) as ctx:
                self.claim(any=True, count=2, within="gpub2:8", one_host=True)
            self.assertIn("no node has 2 free cards", str(ctx.exception.code), "a live run's leases are not reused")
        finally:
            runner.kill()
            runner.wait()
        with ls.locked_store() as leases:
            leases[0].stages = ["/stage/detached"]  # a detached run records its stage instead
        with self.assertRaises(SystemExit):
            self.claim(any=True, count=2, within="gpub2:8", one_host=True)
        with ls.locked_store() as leases:
            leases[0].stages = []
        self.claim(any=True, count=2, within="gpub2:8", one_host=True)  # the run is gone: both reused
        self.assertEqual(len(self.leases()), 2)

    def test_a_multi_gpu_claim_skips_own_leases_with_a_run_and_others_leases(self) -> None:
        self.cards = [card(host="gpub2", index=0, job="8"), card(host="gpub2", index=1, job="8")]
        self.claim("gpub2:8:0", holder="s")
        self.claim("gpub2:8:1", holder="t")
        with self.assertRaises(SystemExit) as ctx:
            self.claim(any=True, count=2, within="gpub2:8", one_host=True)
        self.assertIn("no node has 2 free cards", str(ctx.exception.code))
        self.cards = [card(host="gpub2", index=0, job="8", state="busy"), card(host="gpub2", index=1, job="8")]
        with self.assertRaises(SystemExit):
            self.claim(any=True, count=2, within="gpub2:8", one_host=True)
        self.assertEqual(len(self.leases()), 2)

    def test_release_accepts_host_job_gpu(self) -> None:
        self.cards = [card(host="gpub1", index=0, job="7")]
        self.claim("gpub1:7:0")
        res.cmd_release(argparse.Namespace(targets=["gpub1:7:0"], holder="s", force=False), self.pools)
        self.assertEqual(self.stored(), [])

    def test_extend_sets_a_new_box_from_now_and_keeps_the_lease(self) -> None:
        self.claim("mckennie:0", for_=3600.0)
        with ls.locked_store() as leases:
            leases[0].stages = ["/stage/a"]
            lease_id = leases[0].id
        with contextlib.redirect_stdout(io.StringIO()):
            res.cmd_extend(argparse.Namespace(targets=[f"lease:{lease_id}"], holder="s", for_=30 * 3600.0), self.pools)
        with ls.locked_store() as leases:
            self.assertEqual((leases[0].id, leases[0].stages), (lease_id, ["/stage/a"]))
            self.assertAlmostEqual(leases[0].expires - time.time(), 30 * 3600.0, delta=60)
        with contextlib.redirect_stdout(io.StringIO()):
            res.cmd_extend(argparse.Namespace(targets=["mckennie:0"], holder="s", for_=0.0), self.pools)
        with ls.locked_store() as leases:
            self.assertEqual(leases[0].expires, 0.0, "--for none drops the box")

    def test_a_box_ending_on_a_busy_card_says_how_to_take_it_back(self) -> None:
        lease = ls.new_lease(card(index=2, state="busy"), report(), "s", "", 60.0, run="k4n3bist")
        leases = [lease]
        released = ls.reconcile(leases, [report(card(index=2, state="busy"))], now=lease.expires + 1)
        (why,) = [w for _, w in released]
        self.assertIn("--adopt --run k4n3bist", why)
        self.assertIn("pls res extend", why)

    def test_extend_refuses_someone_elses_lease(self) -> None:
        self.claim("mckennie:0", for_=3600.0)
        with self.assertRaises(SystemExit):
            res.cmd_extend(argparse.Namespace(targets=["mckennie:0"], holder="other", for_=3600.0), self.pools)

    def test_release_and_transfer_accept_the_lease_prefix(self) -> None:
        """`lease:<id>`, the form a refused `pls run --on` suggests, names the lease like its bare id."""
        self.cards = [card(host="gpub1", index=0, job="7"), card(host="gpub1", index=1, job="7")]
        self.claim("gpub1:7:0")
        self.claim("gpub1:7:1")
        with ls.locked_store() as leases:
            first, second = sorted(leases, key=lambda x: x.card)
        moved = argparse.Namespace(targets=[f"lease:{first.id}"], holder="s", to="t", force=False, note="", run="")
        res.cmd_transfer(moved, self.pools)
        with ls.locked_store() as leases:
            self.assertEqual({x.id: x.holder for x in leases}[first.id], "t")
        res.cmd_release(argparse.Namespace(targets=[f"lease:{second.id}"], holder="s", force=False), self.pools)
        self.assertEqual(self.stored(), [first.card])

    def test_bad_lease_windows_are_rejected(self) -> None:
        saved = res.load_config
        try:
            for bad in ("soon", -5, 0, True, float("nan")):
                res.load_config = lambda bad=bad: {"leases": {"grace_min": bad}}
                with self.assertRaises(SystemExit):
                    res.lease_windows()
        finally:
            res.load_config = saved

    def leases(self) -> list[ls.Lease]:
        with ls.locked_store() as leases:
            return list(leases)

    def transfer(self, *targets: str, **kw: object) -> None:
        args = {"targets": list(targets), "holder": "s", "to": "t", "note": "", "run": "", "force": False}
        args.update(kw)
        res.cmd_transfer(argparse.Namespace(**args), self.pools)

    def test_a_busy_card_needs_adopt_and_says_so(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2")
        self.assertIn("--adopt", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_adopt_takes_a_busy_card_and_its_run_renews_it(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.claim("mckennie:2", adopt=True, run="ni2cb9af", holder="b")
        [lease] = self.leases()
        self.assertIn("adopted", out.getvalue())
        self.assertEqual((lease.holder, lease.run), ("b", "ni2cb9af"))
        self.assertGreater(lease.last_active, 0, "an adopted lease starts active")
        idle = card(index=2)  # the run ended: the card is free again
        later = lease.last_active + 31 * MIN
        ls.reconcile([lease], [report(idle)], now=later)
        released = ls.reconcile([lease], [report(idle)], now=later + 31 * MIN)
        self.assertEqual([x.id for x, _ in released], [lease.id])

    def test_adopt_refuses_any_leased_and_unknown_cards(self) -> None:
        with self.assertRaises(SystemExit):
            self.claim(any=True, adopt=True)
        self.claim("mckennie:0")
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:0", adopt=True, holder="b")
        self.assertIn("pls res transfer", str(ctx.exception.code))
        self.cards = [card(index=3, state="unknown")]
        with self.assertRaises(SystemExit):
            self.claim("mckennie:3", adopt=True)
        self.assertEqual(self.stored(), ["mckennie:0"])

    def test_a_login_is_no_holder(self) -> None:
        import getpass

        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:0", holder=getpass.getuser())
        self.assertIn("is a login", str(ctx.exception.code))
        self.pools = [Pool("larg-a100", "ssh", {"user": "labuser"})]
        with self.assertRaises(SystemExit):
            self.claim("mckennie:0", holder="LabUser")
        self.assertEqual(self.stored(), [])
        self.claim("mckennie:0")
        with self.assertRaises(SystemExit) as ctx:
            self.transfer("mckennie:0", to="labuser")
        self.assertIn("is a login", str(ctx.exception.code))
        self.assertEqual([x.holder for x in self.leases()], ["s"])

    def test_a_named_card_missing_from_a_failed_probe_is_probed_again(self) -> None:
        """Concurrent launches crowd a login: one probe fails to read the pool, the next lists the card."""
        probes = []

        def probe(pools: list) -> list:
            probes.append(1)
            if len(probes) == 1:
                return [report(label="larg/mckennie", error="ssh timed out")]
            return [report(*self.cards)]

        res.probe_all = probe
        with mock.patch.object(res.time, "sleep"), contextlib.redirect_stderr(io.StringIO()) as err:
            self.claim("mckennie:0")
        self.assertEqual(len(probes), 2)
        self.assertIn("probing again", err.getvalue())
        self.assertEqual(self.stored(), ["mckennie:0"])

    def test_the_same_index_under_another_job_does_not_count_as_probed(self) -> None:
        """A partial probe listed job 1's card 0 on the host; the wanted card 0 of job 2 is still unread."""
        probes = []

        def probe(pools: list) -> list:
            probes.append(1)
            if len(probes) == 1:
                rep = report(card(host="gpub1", index=0, job="1"), label="horizon (horizon)")
                rep.partial = True
                return [rep]
            return [report(card(host="gpub1", index=0, job="1"), card(host="gpub1", index=0, job="2"))]

        res.probe_all = probe
        with mock.patch.object(res.time, "sleep"), contextlib.redirect_stderr(io.StringIO()):
            self.claim("gpub1:2:0")
        self.assertEqual(len(probes), 2)
        self.assertEqual(len(self.stored()), 1)

    def test_a_card_no_probe_can_read_is_refused_after_the_retries(self) -> None:
        res.probe_all = lambda pools: [report(label="larg/mckennie", error="ssh timed out")]
        with (
            mock.patch.object(res.time, "sleep"),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            self.claim("mckennie:0")
        self.assertIn("could not fully read larg/mckennie", str(ctx.exception.code))

    def test_a_card_absent_from_a_complete_probe_is_refused_at_once(self) -> None:
        probes = []
        res.probe_all = lambda pools: probes.append(1) or [report(*self.cards)]
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:7")
        self.assertIn("not found", str(ctx.exception.code))
        self.assertEqual(len(probes), 1)

    def test_share_needs_min_free_gb(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2", share=True)
        self.assertIn("--min-free-gb", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_share_takes_a_busy_card_with_room_and_starts_unused(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.claim("mckennie:2", share=True, min_free_gb=10)
        self.assertIn("shared", out.getvalue())
        [lease] = self.leases()
        self.assertTrue(lease.shared)
        self.assertEqual(lease.last_active, 0, "the card's use is someone else's")

    def test_share_refuses_a_busy_card_without_room(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2", share=True, min_free_gb=100)
        self.assertIn("under --min-free-gb", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_share_any_takes_a_free_card_first(self) -> None:
        self.claim(any=True, share=True, min_free_gb=10)
        [lease] = self.leases()
        self.assertNotEqual(lease.card, "mckennie:2")
        self.assertFalse(lease.shared)
        self.cards = [card(index=2, state="busy")]
        self.claim(any=True, share=True, min_free_gb=10, holder="b")
        self.assertIn("mckennie:2", self.stored())

    def test_share_mine_shares_only_beside_this_users_own_processes(self) -> None:
        """A recorder beside another user's busy training would slow it: --share-mine never picks that card."""
        import getpass

        from probe import Proc

        theirs = card(index=1, state="busy")
        theirs.procs = [Proc(pid=11, mem_mib=20000, user="zifan", cmd="train.py")]
        ours = card(index=2, state="busy")
        ours.procs = [Proc(pid=12, mem_mib=20000, user=getpass.getuser(), cmd="train.py")]
        self.cards = [theirs, ours]
        self.claim(any=True, share_mine=True, min_free_gb=10)
        [lease] = self.leases()
        self.assertEqual(lease.card, "mckennie:2")
        self.assertTrue(lease.shared)
        self.cards = [theirs]
        with self.assertRaises(SystemExit):
            self.claim(any=True, share_mine=True, min_free_gb=10, holder="b")

    def test_a_recorder_shares_a_card_only_with_other_recorders(self) -> None:
        """Beside the holder's own training a recorder would slow it: --share-recorders joins recorder-only cards."""
        import getpass

        from probe import Proc

        self.cards = [card(index=1), card(index=2)]
        self.claim("mckennie:1")  # a training run's lease
        self.claim("mckennie:2", recorder=True)
        training, filming = card(index=1, state="busy"), card(index=2, state="busy")
        training.procs = [Proc(pid=11, mem_mib=20000, user=getpass.getuser(), cmd="train.py")]
        filming.procs = [Proc(pid=12, mem_mib=20000, user=getpass.getuser(), cmd="video_recorder.py")]
        self.cards = [training]
        with self.assertRaises(SystemExit):
            self.claim(any=True, share_recorders=True, recorder=True, min_free_gb=10, holder="b")
        self.cards = [training, filming]
        self.claim(any=True, share_recorders=True, recorder=True, min_free_gb=10, holder="b")
        joined = [x for x in self.leases() if x.holder == "b"]
        self.assertEqual([(x.card, x.recorder, x.shared) for x in joined], [("mckennie:2", True, True)])

    def test_a_training_run_never_joins_a_recorder_card(self) -> None:
        """--share and --share-mine pass a recorder's lease by: only --share-recorders joins it."""
        import getpass

        from probe import Proc

        self.cards = [card(index=2)]
        self.claim("mckennie:2", recorder=True)
        filming = card(index=2, state="busy")
        filming.procs = [Proc(pid=12, mem_mib=20000, user=getpass.getuser(), cmd="video_recorder.py")]
        self.cards = [filming]
        for mode in ("share", "share_mine"):
            with self.subTest(mode), self.assertRaises(SystemExit):
                self.claim(any=True, min_free_gb=10, holder="b", **{mode: True})

    def test_the_holders_own_training_never_joins_its_recorder_card(self) -> None:
        """Sharing a named card joins the caller's own lease only when both run recorders, or neither does."""
        import getpass

        from probe import Proc

        self.cards = [card(index=2)]
        self.claim("mckennie:2", recorder=True)
        filming = card(index=2, state="busy")
        filming.procs = [Proc(pid=12, mem_mib=20000, user=getpass.getuser(), cmd="video_recorder.py")]
        self.cards = [filming]
        with self.assertRaises(SystemExit):
            self.claim("mckennie:2", share_mine=True, min_free_gb=2)
        self.claim("mckennie:2", share_recorders=True, recorder=True, min_free_gb=2)

    def test_share_never_takes_a_card_no_run_can_start_on(self) -> None:
        """A card CUDA hides (or numbers apart) is held; --share must not read it as a busy card with room."""
        bad = card(index=2, state="held")
        bad.unusable = True
        self.cards = [bad]
        with self.assertRaises(SystemExit):
            self.claim(any=True, share=True, min_free_gb=10)
        self.assertEqual(self.stored(), [])

    def test_a_named_card_no_run_can_start_on_is_refused_with_the_reason(self) -> None:
        bad = card(index=2, state="held")
        bad.unusable, bad.note = True, "disk full: 1.0 GB free"
        self.cards = [bad]
        for kw in ({}, {"share": True, "min_free_gb": 10}):
            with self.subTest(kw=kw), self.assertRaises(SystemExit) as ctx:
                self.claim("mckennie:2", **kw)
            self.assertIn("disk full: 1.0 GB free", str(ctx.exception.code))
        self.assertEqual(self.stored(), [])

    def test_a_claim_starts_the_prune_on_the_full_boxes_it_meets(self) -> None:
        import evaluate as ev

        pools = [Pool("larg", "ssh", {"user": "me"})]
        full, ok = card(host="box1"), card(host="box2")
        full.disk_full = "disk full"
        hold_full_disks([report(full)])
        self.cards = [full, ok]
        base = {"count": 1, "min_free_gb": 0, "pool": None, "holder": "s", "note": "", "for_": 0.0}
        cases = (
            (["box1:1"], None, [("box1", True)]),
            (["box1:1"], 150.0, [("box1", True)]),  # waits through two more probes
            (["box2:1"], None, []),
            ([], None, [("box1", False)]),
        )
        for cards, wait, want in cases:
            with (
                self.subTest(cards=cards, wait=wait),
                mock.patch.object(ev, "prune_ssh_runs") as prune,
                mock.patch.object(res.time, "monotonic", side_effect=iter(range(0, 6000, 60))),
                mock.patch.object(res.time, "sleep"),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                args = argparse.Namespace(**base, cards=cards, any=not cards, wait=wait)
                with self.assertRaises(SystemExit) if cards == ["box1:1"] else contextlib.nullcontext():
                    res.claim(args, pools)
                self.assertEqual([(c.args[0].host, c.kwargs["force"]) for c in prune.call_args_list], want)
            with ls.locked_store() as leases:
                leases.clear()

    def test_a_full_box_whose_prune_cannot_start_leaves_the_claim_alone(self) -> None:
        import evaluate as ev

        full, ok = card(host="box1"), card(host="box2")
        full.disk_full = "disk full"
        hold_full_disks([report(full)])
        self.cards = [full, ok]
        real_run = subprocess.run

        def hang(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            if "res-eval/.prune.lock" in cmd[-1]:
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return real_run(cmd, **kw)

        cases = (({}, "no ssh user"), ({"user": "me"}, "did not answer"))
        for settings, said in cases:
            self.pools, err = [Pool("larg", "ssh", settings)], io.StringIO()
            with (
                self.subTest(said=said),
                mock.patch.dict(os.environ),
                mock.patch.object(ev.subprocess, "run", hang),
                contextlib.redirect_stderr(err),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                os.environ.pop("LARG_USER", None)
                self.claim(any=True)
                self.assertIn(said, err.getvalue())
                self.assertEqual(self.stored(), ["box2:1"])
            with ls.locked_store() as leases:
                leases.clear()

    def test_a_yielding_lease_gives_no_card_a_run_cannot_start_on(self) -> None:
        full, ok = card(host="box1"), card(host="box2")
        full.state, full.unusable, full.note = "held", True, "disk full"
        seen = [(c, report(c)) for c in (full, ok)]
        yielding = frozenset({ls.card_key(full)})
        args = argparse.Namespace(any=True, count=1, cards=[], min_free_gb=0, holder="s", pool=None)
        taken = {ls.card_key(full): lease_on(full)}
        self.assertEqual([c.host for c, _ in res._choose(seen, taken, args, yielding)], ["box2"])
        args.any, args.cards = False, ["box1:1"]
        with self.assertRaises(res.Busy) as ctx:
            res._choose(seen, taken, args, yielding)
        self.assertIn("disk full", str(ctx.exception))

    def test_share_joins_the_holders_own_lease_before_any_run_uses_it(self) -> None:
        """Parallel launches to one card: the second's --share joins the lease the first just took, not refuse."""
        self.claim("mckennie:0")
        [first] = self.leases()
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:0")
        self.assertIn("already yours", str(ctx.exception.code))
        ns = argparse.Namespace(cards=["mckennie:0"], any=False, count=1, min_free_gb=10, pool=None, holder="s",
                                note="", for_=0.0, share=True)  # fmt: skip
        [(lease, _, _)] = res.claim(ns, self.pools)[0]
        self.assertEqual(lease.id, first.id)
        self.assertEqual(ns.reused, {first.id})
        self.assertEqual([x.id for x in self.leases()], [first.id])

    def test_a_run_reuses_the_holders_own_lease_only_once_no_run_is_on_it(self) -> None:
        self.claim("mckennie:0")
        [lease] = self.leases()
        self.claim("mckennie:0", reuse=True)
        self.assertEqual([x.id for x in self.leases()], [lease.id], "an idle lease is run on as it is")
        with self.assertRaises(SystemExit):
            self.claim(any=True, reuse=True, pool=["larg"], min_free_gb=0, count=len(self.cards))

        def refused(**marks: object) -> None:
            with ls.locked_store() as leases:
                for key, val in marks.items():
                    setattr(leases[0], key, val)
            with self.subTest(marks), self.assertRaises(res.Busy) as ctx:
                self.claim("mckennie:0", reuse=True)
            self.assertIn("is yours", str(ctx.exception.code))

        with mock.patch.object(ls, "pls_run_live", lambda pid: pid == 7):
            refused(runner_pid=7)
            refused(runner_pid=0, joined=[7])
        with mock.patch.object(ls, "batch_live", lambda x: x.batch_pid == 7):
            refused(joined=[], batch_pid=7)
        with mock.patch.object(ls, "batch_live", lambda x: True), ls.locked_store() as leases:
            leases[0].batch_pid = os.getppid()
        with mock.patch.object(ls, "batch_live", lambda x: True):
            self.claim("mckennie:0", reuse=True)  # a batch's own job
        with mock.patch.object(res, "live_runs", return_value=({}, {lease.id}, set())):
            refused(batch_pid=0, stage="/s/a", stages=["/s/a"])
        with (
            mock.patch.object(res, "live_runs", return_value=({}, set(), {lease.id})),
            mock.patch.object(res, "PROBE_RETRY_S", 0.0),
            self.assertRaises(res.Unprobed),
        ):
            self.claim("mckennie:0", reuse=True)  # not read is not ended
        with mock.patch.object(res, "live_runs", return_value=({}, set(), set())):
            self.claim("mckennie:0", reuse=True)  # its recorded run ended
        with ls.locked_store() as leases:
            leases[0].stage, leases[0].stages = "", []
        for state in ("busy", "held", "unknown"):
            self.cards = [card(index=0, state=state)]
            refused()
        self.assertEqual([x.id for x in self.leases()], [lease.id])

    def test_a_run_detached_since_the_live_check_still_holds_its_card(self) -> None:
        self.claim("mckennie:0")

        def checked(_: object) -> tuple:
            with ls.locked_store() as leases:
                leases[0].stage, leases[0].stages = "/s/new", ["/s/new"]
            return {}, set(), set()

        with mock.patch.object(res, "live_runs", checked), self.assertRaises(res.Busy):
            self.claim("mckennie:0", reuse=True)

    def test_a_shared_lease_is_reused_beside_the_cards_other_user(self) -> None:
        other, own = Proc(1, 4000, "them"), Proc(2, 4000, "me")
        self.cards = [card(index=0, state="busy")]
        self.cards[0].procs = [other]
        self.claim("mckennie:0", share=True, min_free_gb=10)
        [lease] = self.leases()
        with ls.locked_store() as leases:
            leases[0].owner = "me"
        self.claim("mckennie:0", reuse=True)
        self.assertEqual([x.id for x in self.leases()], [lease.id])
        self.cards[0].mem_used = 81000
        with self.assertRaisesRegex(res.Busy, "under --min-free-gb"):
            self.claim("mckennie:0", reuse=True, share=True, min_free_gb=10)
        self.cards[0].procs = [other, own]
        with self.assertRaises(res.Busy):
            self.claim("mckennie:0", reuse=True)

    def test_a_guests_run_on_an_opened_card_is_not_the_owners(self) -> None:
        self.cards = [card(index=0)]
        self.claim("mckennie:0")
        own, guest = Proc(1, 4000, "me"), Proc(2, 4000, "me")  # one login runs both holders
        self.cards = [card(index=0, state="busy")]
        self.cards[0].procs = [own]
        with ls.locked_store() as leases:
            leases[0].open, leases[0].owner = True, "me"
        self.claim("mckennie:0", holder="guest", share=True, min_free_gb=10)
        self.cards[0].procs = [own, guest]
        with self.assertRaises(res.Busy):
            self.claim("mckennie:0", reuse=True)
        self.cards[0].procs = [guest]
        self.claim("mckennie:0", reuse=True)
        with ls.locked_store() as leases:
            leases[0].open = False  # closing the card ends no guest's run
        self.claim("mckennie:0", reuse=True)
        self.assertEqual(len(self.leases()), 2)

    def test_sharing_ones_own_card_keeps_the_first_runs_process_on_the_lease(self) -> None:
        with mock.patch.object(ls, "pls_run_live", lambda pid: pid in (7, 8)):
            self.claim("mckennie:0", runner_pid=7)
            self.claim("mckennie:0", reuse=True, share=True, min_free_gb=10, runner_pid=8)
            self.assertEqual(self.leases()[0].runner_pid, 7)
            with self.assertRaises(res.Busy):
                self.claim("mckennie:0", reuse=True, runner_pid=9)

    def test_a_detached_run_on_this_machine_is_checked_here(self) -> None:
        stages = {}
        for name in ("live", "done"):
            d = Path(self.dir.name) / name
            d.mkdir()
            proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
            self.addCleanup(proc.wait)
            self.addCleanup(proc.kill)
            (d / "pid").write_text(str(proc.pid))
            stages[name] = (str(d), proc)
        reused = Path(self.dir.name) / "reused"  # ended, its pid another process's now
        reused.mkdir()
        (reused / "pid").write_text(str(stages["live"][1].pid))
        (reused / "status").write_text("0")
        stages["done"][1].kill()
        stages["done"][1].wait()
        dirs = [*(d for d, _ in stages.values()), str(reused)]
        leases = [lease_on(card(index=i), stage=d, stages=[d]) for i, d in enumerate(dirs)]
        for lease in leases:
            lease.report = "local"
        ended = res.stage_run_states(leases, [Pool("local", "local", {})])
        self.assertEqual(ended, {"local": {stages["done"][0], str(reused)}})

    def test_joining_ones_own_busy_lease_still_needs_min_free_gb(self) -> None:
        self.claim("mckennie:2", share=True, min_free_gb=10)
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2", share=True, min_free_gb=100)
        self.assertIn("under --min-free-gb", str(ctx.exception.code))
        self.assertEqual(len(self.leases()), 1)

    def test_a_joined_lease_outlives_the_run_that_claimed_it(self) -> None:
        """Two runs on one fresh lease: the claimer ends first and keeps it while the joiner lives, then it goes."""
        import evaluate as ev

        self.claim("mckennie:0")
        [lease] = self.leases()
        with mock.patch.object(ls, "pls_run_live", lambda pid: True), contextlib.redirect_stderr(io.StringIO()):
            ev._set_joined([lease.id], add=True)
            self.assertEqual(ev._release_claimed([lease.id], ""), {lease.id})
            self.assertEqual([x.id for x in self.leases()], [lease.id])
            ev._set_joined([lease.id], add=False)
            self.assertEqual(ev._release_claimed([lease.id], ""), set())
        self.assertEqual(self.leases(), [])

    def test_a_detached_joiners_stage_keeps_the_lease_but_the_runs_own_does_not(self) -> None:
        import evaluate as ev

        self.claim("mckennie:0")
        [lease] = self.leases()
        with ls.locked_store() as leases:
            leases[0].stages, leases[0].stage = ["/s/mine", "/s/other"], "/s/other"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ev._release_claimed([lease.id], "/s/mine"), {lease.id})
            with ls.locked_store() as leases:
                leases[0].stages, leases[0].stage = ["/s/mine"], "/s/mine"
            self.assertEqual(ev._release_claimed([lease.id], "/s/mine"), set())

    def test_share_never_takes_a_card_another_session_leased(self) -> None:
        self.claim("mckennie:2", share=True, min_free_gb=10)
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2", share=True, min_free_gb=10, holder="b")
        self.assertIn("is leased", str(ctx.exception.code))

    def test_an_opened_card_takes_a_second_lease_with_share(self) -> None:
        """Its holder opens it; another session's --share takes a lease of its own, and each releases only its own."""
        self.claim("mckennie:2", share=True, min_free_gb=10)
        res.cmd_open(argparse.Namespace(targets=["mckennie:2"], holder="s", close=False), self.pools)
        with self.assertRaises(SystemExit):
            self.claim("mckennie:2", holder="b")  # an open card still needs --share
        self.claim("mckennie:2", share=True, min_free_gb=10, holder="b")
        self.assertEqual(sorted(x.holder for x in self.leases()), ["b", "s"])
        self.assertTrue(all(x.shared for x in self.leases()), "each sharer's activity is its own processes only")
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:2", share=True, min_free_gb=10, holder="c")
        self.assertIn("is leased", str(ctx.exception.code), "b's lease is not open: a third session waits")
        release = {"targets": ["mckennie:2"], "holder": "s", "force": False}
        with contextlib.redirect_stdout(io.StringIO()):
            res.cmd_release(argparse.Namespace(**release), self.pools)
        self.assertEqual([x.holder for x in self.leases()], ["b"], "the card named s's own lease only")

    def test_a_sharer_on_a_free_reading_open_card_ignores_the_owners_processes(self) -> None:
        self.claim("mckennie:0")
        res.cmd_open(argparse.Namespace(targets=["mckennie:0"], holder="s", close=False), self.pools)
        self.claim("mckennie:0", share=True, min_free_gb=1, holder="b")
        [theirs] = [x for x in self.leases() if x.holder == "b"]
        self.assertTrue(theirs.shared, "the owner's later same-login run is not b's activity")

    def test_only_the_holder_opens_a_card(self) -> None:
        self.claim("mckennie:0")
        with self.assertRaises(SystemExit) as ctx:
            res.cmd_open(argparse.Namespace(targets=["mckennie:0"], holder="b", close=False), self.pools)
        self.assertIn("held by someone else", str(ctx.exception.code))
        self.assertFalse(self.leases()[0].open)

    def test_a_shared_lease_lives_on_the_holders_processes_only(self) -> None:
        theirs = card(index=2, state="busy", user="other")
        lease = ls.new_lease(theirs, report(theirs), "s", "", 0, shared=True)
        ls.reconcile([lease], [report(theirs)], now=T0)
        self.assertFalse(lease.conflict, "other users on a shared card are expected")
        self.assertEqual(lease.last_active, 0, "their run is not the holder's activity")
        both = card(index=2, state="busy", user="other")
        both.procs.append(Proc(2, 3000, "me"))
        ls.reconcile([lease], [report(both)], now=T0 + MIN)
        self.assertEqual(lease.last_active, T0 + MIN)
        later = T0 + MIN
        ls.reconcile([lease], [report(theirs)], now=later + MIN)
        released = ls.reconcile([lease], [report(theirs)], now=later + 32 * MIN)
        self.assertEqual([x.id for x, _ in released], [lease.id], "its own run ended: the lease lapses")

    def test_a_neighbor_under_the_same_login_is_not_the_holders_activity(self) -> None:
        same = card(index=2, state="busy", user="me")  # another session's run, same OS user as the holder
        lease = ls.new_lease(same, report(same), "s", "", 0, shared=True)
        self.assertEqual(lease.neighbors, ["1"])
        ls.reconcile([lease], [report(same)], now=T0)
        self.assertEqual(lease.last_active, 0, "the neighbor's run keeps nothing alive")
        released = ls.reconcile([lease], [report(same)], now=T0 + 32 * MIN)
        self.assertEqual([x.id for x, _ in released], [lease.id])
        lease = ls.new_lease(same, report(same), "s", "", 0, shared=True)
        mine = card(index=2, state="busy", user="me")
        mine.procs.append(Proc(9, 3000, "me"))
        ls.reconcile([lease], [report(mine)], now=T0 + MIN)
        self.assertEqual(lease.last_active, T0 + MIN, "a process started after the claim is the holder's run")

    def test_a_card_you_hold_names_its_lease_instead_of_waiting(self) -> None:
        self.claim("mckennie:0")
        [lease] = self.leases()
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:0")
        self.assertNotIsInstance(ctx.exception, res.Busy, "--wait would never see it free")
        self.assertIn(f"--on lease:{lease.id}", str(ctx.exception.code))
        self.assertEqual(self.stored(), ["mckennie:0"])

    def test_transfer_moves_the_lease_and_records_the_previous_holder(self) -> None:
        self.claim("mckennie:0", note="seed 1")
        with contextlib.redirect_stdout(io.StringIO()):
            self.transfer("mckennie:0", run="u1ae5im1")
        [lease] = self.leases()
        self.assertEqual((lease.holder, lease.previous, lease.note, lease.run), ("t", "s", "seed 1", "u1ae5im1"))

    def test_transfer_needs_the_holder_or_force_and_an_existing_lease(self) -> None:
        self.claim("mckennie:0")
        with self.assertRaises(SystemExit):
            self.transfer("mckennie:0", holder="other")
        with self.assertRaises(SystemExit):
            self.transfer("mckennie:1")
        self.assertEqual([x.holder for x in self.leases()], ["s"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.transfer("mckennie:0", holder="other", force=True)
        self.assertEqual([x.holder for x in self.leases()], ["t"])

    def test_release_needs_the_holder_or_force(self) -> None:
        self.claim("mckennie:0")
        with self.assertRaises(SystemExit):
            res.cmd_release(argparse.Namespace(targets=["mckennie:0"], holder="other", force=False), self.pools)
        self.assertEqual(self.stored(), ["mckennie:0"])
        res.cmd_release(argparse.Namespace(targets=["mckennie:0"], holder="other", force=True), self.pools)
        self.assertEqual(self.stored(), [])

    def test_release_refuses_a_lease_a_live_batch_runs_on(self) -> None:
        self.claim("mckennie:0")
        batch = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--jobs"])
        self.addCleanup(batch.wait)
        self.addCleanup(batch.kill)
        with ls.locked_store() as leases:
            leases[0].batch_pid = batch.pid
        release = argparse.Namespace(targets=["mckennie:0"], holder="s", force=False)
        with self.assertRaises(SystemExit) as ctx:
            res.cmd_release(release, self.pools)
        self.assertIn(str(batch.pid), str(ctx.exception.code))
        self.assertEqual(self.stored(), ["mckennie:0"])
        res.cmd_release(argparse.Namespace(targets=["mckennie:0"], holder="s", force=True), self.pools)
        self.assertEqual(self.stored(), [])

    def test_a_dead_or_reused_batch_pid_does_not_hold_the_lease(self) -> None:
        self.claim("mckennie:0")
        with ls.locked_store() as leases:
            leases[0].batch_pid = os.getpid()  # alive, but not a --jobs process
        with contextlib.redirect_stdout(io.StringIO()):
            res.cmd_release(argparse.Namespace(targets=["mckennie:0"], holder="s", force=False), self.pools)
        self.assertEqual(self.stored(), [])

    def test_a_claim_on_your_own_card_never_prints_a_claimable_id(self) -> None:
        self.claim("mckennie:0")
        with ls.locked_store() as leases:
            lease_id = leases[0].id
        with self.assertRaises(SystemExit) as ctx:
            self.claim("mckennie:0")
        text = str(ctx.exception.code)
        self.assertIn(f"--on lease:{lease_id}", text)
        self.assertNotRegex(text, r"(claimed|lease|adopted) [0-9a-f]{6}")


class ReservationTest(CommandBase):
    """Priority on cards: others may use them meanwhile, and their leases yield when the priority holder claims."""

    def reserve(self, *cards: str, **kw: object) -> str:
        args = {"cards": list(cards), "pool": None, "count": 1, "holder": "P", "eta": "10m-60m",
                "for_": 24 * 3600.0, "note": "BFM-Zero retrain", "end": None}  # fmt: skip
        args.update(kw)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            res.cmd_reserve(argparse.Namespace(**args), self.pools)
        return out.getvalue()

    def claim_err(self, *cards: str, **kw: object) -> str:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.claim(*cards, **kw)
        return err.getvalue()

    def state(self) -> tuple[list[ls.Lease], list[ls.Reservation]]:
        with ls.locked_state() as (leases, reservations):
            return list(leases), list(reservations)

    def test_a_pool_reservation_marks_current_leases_and_names_their_holders(self) -> None:
        self.claim_err("mckennie:0", holder="a")
        out = self.reserve(pool="larg", count=2)
        [lease], [r] = self.state()
        self.assertEqual(lease.yield_to, r.id)
        self.assertIn("a: mckennie:0", out)

    def test_others_may_lease_a_reserved_card_and_are_told_it_yields(self) -> None:
        self.reserve("mckennie:1")
        err = self.claim_err("mckennie:1", holder="b")
        [lease], [r] = self.state()
        self.assertEqual((lease.holder, lease.yield_to), ("b", r.id))
        self.assertIn("reserved by P", err)

    def test_the_priority_holder_takes_a_yielding_card_even_while_its_run_is_busy(self) -> None:
        self.claim_err("mckennie:2", holder="a", adopt=True)  # a's run is on the busy card
        self.reserve("mckennie:2", eta="now")
        err = self.claim_err("mckennie:2", holder="P", for_=2 * 3600.0)
        [lease], [r] = self.state()
        self.assertEqual((lease.holder, lease.previous, lease.yield_to), ("P", "a", ""))
        self.assertAlmostEqual(lease.expires, ls.time.time() + 2 * 3600.0, delta=60)  # the claim's --for applies
        self.assertTrue(r.used)
        self.assertIn("TOOK mckennie:2 from a", err)

    def test_a_taken_lease_names_the_new_holders_process_not_the_old_ones(self) -> None:
        with mock.patch.object(ls, "pls_run_live", lambda pid: pid in (7, 8)):
            self.claim_err("mckennie:0", holder="a", runner_pid=7)
            self.reserve("mckennie:0", eta="now")
            self.claim_err("mckennie:0", holder="P", runner_pid=8)
        [lease], _ = self.state()
        self.assertEqual((lease.holder, lease.runner_pid), ("P", 8))

    def test_others_take_unreserved_cards_first(self) -> None:
        self.reserve("mckennie:0")
        self.claim_err(any=True, holder="b")
        self.assertEqual(self.stored(), ["mckennie:1"])

    def test_a_used_reservation_ends_when_its_cards_are_released(self) -> None:
        self.reserve("mckennie:0")
        self.claim_err("mckennie:0", holder="P")
        lease = self.state()[0][0]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res.cmd_release(argparse.Namespace(targets=[lease.id], holder="P", force=False), self.pools)
        self.assertEqual(self.state(), ([], []))

    def test_a_reservation_ends_at_its_time_box_and_its_leases_stop_yielding(self) -> None:
        r = ls.Reservation("r1", "P", pool="larg", count=1, expires=T0 + 10 * MIN)
        lease = lease_on(card(index=0), holder="a", yield_to="r1")
        reservations = [r]
        self.assertEqual(ls.settle(reservations, [lease], now=T0), [])
        self.assertEqual([why for _, why in ls.settle(reservations, [lease], now=T0 + 11 * MIN)], ["time box ended"])
        self.assertEqual((reservations, lease.yield_to), ([], ""))

    def test_ending_a_reservation_frees_its_leases(self) -> None:
        self.claim_err("mckennie:0", holder="a")
        self.reserve(pool="larg")
        self.reserve(end="")
        [lease], reservations = self.state()
        self.assertEqual((lease.yield_to, reservations), ("", []))

    def test_updating_the_eta_keeps_one_reservation(self) -> None:
        self.reserve(pool="larg", eta="1h")
        self.reserve(pool="larg", eta="now")
        [r] = self.state()[1]
        self.assertLessEqual(r.eta_hi, ls.time.time() + 1)

    def test_parse_eta(self) -> None:
        self.assertEqual(ls.parse_eta("now", now=T0), (T0, T0))
        self.assertEqual(ls.parse_eta("10m-60m", now=T0), (T0 + 10 * MIN, T0 + 60 * MIN))
        self.assertEqual(ls.parse_eta("30m", now=T0), (T0 + 30 * MIN, T0 + 30 * MIN))
        for bad in ("60m-10m", "soon", "-5m"):
            with self.assertRaises(ValueError):
                ls.parse_eta(bad, now=T0)

    def test_a_card_run_announces_the_yield_then_the_takeover(self) -> None:
        import evaluate

        self.claim_err("mckennie:2", holder="a", adopt=True)
        lease = self.state()[0][0]
        self.assertEqual(evaluate.lease_notice(lease.id, "a"), "")
        self.reserve("mckennie:2", eta="now")
        self.assertIn("YIELD", evaluate.lease_notice(lease.id, "a"))
        self.claim_err("mckennie:2", holder="P")
        self.assertIn("PREEMPTED", evaluate.lease_notice(lease.id, "a"))


class StagingHeartbeatTest(TempStore):
    """A card run's stage can outlast the idle window; the lease stays active until the run starts."""

    def test_the_heartbeat_keeps_the_lease_active_while_staging(self) -> None:
        import evaluate

        with ls.locked_store() as leases:
            leases.append(lease_on(card(index=0), idle_since=T0, last_active=0.0))
            lease_id = leases[0].id
        saved = evaluate.STAGING_TOUCH_S
        evaluate.STAGING_TOUCH_S = 0.05
        try:
            beat = evaluate._LeaseHeartbeat(lease_id).start()
            ls.time.sleep(0.2)
            beat.stop()
            beat.stop()  # a second stop (the run's finally) is harmless
        finally:
            evaluate.STAGING_TOUCH_S = saved
        with ls.locked_store() as leases:
            self.assertEqual(leases[0].idle_since, 0.0)
            self.assertGreater(leases[0].last_active, T0)

    def test_no_lease_no_heartbeat(self) -> None:
        import evaluate

        beat = evaluate._LeaseHeartbeat("").start()
        beat.stop()
        self.assertFalse(beat._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
