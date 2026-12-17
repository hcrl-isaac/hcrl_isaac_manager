"""`pls announce` (src/hcrl_cli/announce.py): addressing, validation, delivery by the hook, blocking.

Gmail is stubbed: the board is an in-memory dict and mail is recorded, never sent.
"""

import argparse
import datetime as dt
import email
import email.policy
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from hcrl_cli import announce as an

INFRA, WMFB, BFM = "chan_01AqrMYtZ3XoMjTepeJxtMyy", "chan_01WorldModelFBxxxxxxxx", "chan_01ManipBFMxxxxxxxxxxx"
PROJECTS = {INFRA: {"name": "infra"}, WMFB: {"name": "world-model FB"}, BFM: {"name": "manipulation BFM"}}


def item(
    iid: str,
    to: list[str],
    frm: str = INFRA,
    urgent: bool = False,
    block: tuple[str, ...] | list[str] = (),
    block_for: dt.timedelta | None = None,
    age: dt.timedelta = dt.timedelta(0),
    life: dt.timedelta = dt.timedelta(days=1),
) -> dict:
    created = an.now() - age
    return {
        "kind": "item",
        "_mid": f"m-{iid}",
        "id": iid,
        "from": frm,
        "to": list(to),
        "urgent": urgent or bool(block),
        "why": "bundles move at 14:00, runs reading them fail" if urgent or block else None,
        "block": list(block),
        "block_until": an.stamp(created + block_for) if block_for else None,
        "created": an.stamp(created),
        "expires": an.stamp(created + life),
        "text": f"text of {iid}",
    }


def board(*items: dict, acks: tuple[str, ...] | list[str] = ()) -> dict:
    recs = {i["_mid"]: i for i in items}
    return {
        "fetched": 0,
        "records": recs,
        "items": {i["id"]: i for i in items},
        "acks": list(acks),
        "projects": PROJECTS,
    }


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patches = [
            mock.patch.object(an, "CACHE", Path(self.tmp.name)),
            mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "s1"}, clear=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("PLS_PROJECT", None)
        self.board = board()
        self.mail, self.archived = [], []
        for name, fn in (
            ("load_board", lambda max_age=an.REFRESH_S: self.board),
            ("post", lambda record, subject, text, **kw: self.mail.append((record, subject)) or "mid"),
            ("archive", lambda ids: self.archived.append(list(ids))),
        ):
            p = mock.patch.object(an, name, side_effect=fn)
            p.start()
            self.addCleanup(p.stop)

    def as_project(self, pid: str, name: str | None = None, role: str | None = None, thread: str | None = None) -> None:
        state = {"project": pid, "name": name, "seen": [], "role": role, "thread": thread}
        an._write_json(an.session_file("s1"), state)


class TestAddressing(Base):
    def test_names_match_ignoring_case_and_spaces(self) -> None:
        self.assertEqual(an.resolve("Manipulation bfm", PROJECTS), BFM)
        self.assertEqual(an.resolve("world-model-fb", PROJECTS), WMFB)
        self.assertEqual(an.resolve("all", PROJECTS), an.ALL)
        self.assertEqual(an.resolve(WMFB, PROJECTS), WMFB)

    def test_unknown_name_suggests_the_nearest(self) -> None:
        with self.assertRaisesRegex(an.AnnounceError, 'did you mean "manipulation BFM"'):
            an.resolve("manipulation bfm2", PROJECTS)

    def test_shared_name_asks_for_the_id(self) -> None:
        with self.assertRaisesRegex(an.AnnounceError, "give the id"):
            an.resolve("infra", {**PROJECTS, "chan_01Otherxxxxxxxxxxxxxx": {"name": "Infra"}})

    def test_identity_from_a_wake(self) -> None:
        wake = '<wake><project id="chan_01AqrMYtZ3XoMjTepeJxtMyy" name="infra" type="project">'
        self.assertEqual(an.learn_identity(wake), (INFRA, "infra"))
        start = 'Project: "infra" (id: `chan_01AqrMYtZ3XoMjTepeJxtMyy`)'
        self.assertEqual(an.learn_identity(start), (INFRA, None))
        self.assertEqual(an.context_name(start), "infra")
        self.assertEqual(an.learn_identity("export PLS_PROJECT=chan_01AqrMYtZ3XoMjTepeJxtMyy; pls run"), (INFRA, None))
        self.assertEqual(an.learn_identity("no project here"), (None, None))


class TestOwnProject(Base):
    def test_an_item_a_project_sends_itself_reaches_it_and_its_broadcasts_do_not(self) -> None:
        b = board(item("a1", [INFRA]), item("a2", [an.ALL]), item("a3", [WMFB]))
        self.assertEqual([it["id"] for it in an.for_project(b, INFRA)], ["a1"], "a run's watch announces to its owner")
        self.assertEqual([it["id"] for it in an.for_project(b, WMFB)], ["a2", "a3"])


class TestSend(Base):
    def send(self, *argv: str) -> tuple[dict, str]:
        args = an.parser().parse_args(list(argv))
        an.send(args)
        return self.mail[-1]

    def test_normal_send_writes_one_item(self) -> None:
        self.as_project(INFRA, "infra")
        it, message = self.send("--to", "world-model FB", "bundles renamed")
        self.assertEqual((it["from"], it["to"], it["urgent"]), (INFRA, [WMFB], False))
        self.assertEqual(an.parse_stamp(it["expires"]) - an.parse_stamp(it["created"]), dt.timedelta(days=1))
        self.assertEqual(message, "infra -> world-model FB: bundles renamed")

    def test_a_repeat_within_minutes_is_not_sent_again(self) -> None:
        self.as_project(INFRA, "infra")
        self.send("--to", "world-model FB", "bundles renamed")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.send(an.parser().parse_args(["--to", "world-model FB", "bundles renamed"]))
        self.assertEqual(len(self.mail), 1)
        self.assertIn("already sent", out.getvalue())

    def test_urgent_needs_a_real_why(self) -> None:
        self.as_project(INFRA)
        for argv in (["--urgent"], ["--urgent", "--why", "soon"]):
            with self.assertRaisesRegex(an.AnnounceError, "need --why"):
                self.send("--to", "infra", *argv, "x")
        with self.assertRaisesRegex(an.AnnounceError, "goes with --urgent"):
            self.send("--to", "infra", "--why", "a long enough reason to matter", "x")

    def test_block_needs_a_short_timeout(self) -> None:
        self.as_project(INFRA)
        why = ["--why", "bundles move at 14:00, runs reading them fail"]
        with self.assertRaisesRegex(an.AnnounceError, "needs --block-for"):
            self.send("--to", "all", "--block", "run", *why, "x")
        with self.assertRaisesRegex(an.AnnounceError, "at most 1h"):
            self.send("--to", "all", "--block", "run", "--block-for", "2h", *why, "x")
        with self.assertRaisesRegex(an.AnnounceError, "never announce"):
            self.send("--to", "all", "--block", "announce", "--block-for", "1h", *why, "x")
        it, message = self.send("--to", "all", "--block", "run,stage", "--block-for", "30m", *why, "x")
        self.assertEqual((it["block"], it["urgent"]), (["run", "stage"], True))
        self.assertTrue(message.startswith("[blocking] infra -> all"))

    def test_a_reply_goes_to_the_sending_thread(self) -> None:
        q = item("q1", [INFRA], frm=BFM)
        q["from_thread"] = "cmsg_B1"
        self.board = board(q)
        self.as_project(INFRA, "infra", role="thread", thread="cmsg_I1")
        it, message = self.send("--to", "manipulation BFM", "first")
        self.assertEqual((it["from_thread"], it["thread"]), ("cmsg_I1", None))
        an.reply(an._subparser("reply").parse_args(["q1", "the cfg field is spawn_height"]))
        it, message = self.mail[-2]  # then the ack
        self.assertEqual((it["to"], it["thread"], it["from_thread"]), ([BFM], "cmsg_B1", "cmsg_I1"))
        self.assertEqual(message, "infra -> manipulation BFM: the cfg field is spawn_height")

    def test_expiry_is_capped(self) -> None:
        self.as_project(INFRA)
        with self.assertRaisesRegex(an.AnnounceError, "at most 14d"):
            self.send("--to", "all", "--expires", "15d", "x")

    def test_empty_text_and_bad_verbs_are_refused(self) -> None:
        self.as_project(INFRA)
        with self.assertRaisesRegex(an.AnnounceError, "text is empty"):
            self.send("--to", "all", "  ")
        why = ["--why", "bundles move at 14:00, runs reading them fail"]
        with self.assertRaisesRegex(an.AnnounceError, "takes pls verbs"):
            self.send("--to", "all", "--block", "runs", "--block-for", "1h", *why, "x")
        with self.assertRaisesRegex(an.AnnounceError, "at most 1h"):
            self.send("--to", "all", "--block", "run", "--block-for", "0m", *why, "x")

    def test_unknown_sender_is_refused(self) -> None:
        with self.assertRaisesRegex(an.AnnounceError, "can't tell which project"):
            self.send("--to", "all", "x")


class TestHook(Base):
    def run_hook(self, event: str, prompt: str | None = None) -> dict | None:
        e = {"hook_event_name": event, "session_id": "s1"}
        if prompt is not None:
            e["prompt"] = prompt
        return an.hook(e)

    def wake(self, pid: str = WMFB, name: str = "world-model FB", thread: str | None = None) -> str:
        msg = '<message trigger="true" from="human">hi</message>'
        inner = f'<thread ts="{thread}">{msg}</thread>' if thread else f"\n  {msg}"
        return f'<wake reason="mention"><project id="{pid}" name="{name}" type="project">{inner}</project></wake>'

    def test_turn_start_delivers_once_and_learns_the_project(self) -> None:
        self.board = board(item("a1", [WMFB]), item("a2", [BFM]), item("a3", ["all"]), item("a4", ["all"], frm=WMFB))
        out = self.run_hook("UserPromptSubmit", self.wake())
        text = out["hookSpecificOutput"]["additionalContext"]
        self.assertIn("text of a1", text)
        self.assertIn("text of a3", text)
        self.assertNotIn("text of a2", text)  # someone else's
        self.assertNotIn("text of a4", text)  # its own
        self.assertIsNone(self.run_hook("UserPromptSubmit", self.wake()))
        self.assertEqual(an.identity(), (WMFB, "world-model FB"))

    def test_threads_get_urgent_items_and_replies_to_them(self) -> None:
        self.board = board(item("n1", [WMFB]), item("u1", [WMFB], urgent=True), item("r1", [WMFB]), item("r2", [WMFB]))
        self.board["items"]["r1"]["thread"] = "cmsg_T1"
        self.board["items"]["r2"]["thread"] = "cmsg_T2"
        text = self.run_hook("UserPromptSubmit", self.wake(thread="cmsg_T1"))["hookSpecificOutput"]["additionalContext"]
        self.assertIn("text of u1", text)
        self.assertIn("text of r1", text)
        self.assertNotIn("text of n1", text)  # the coordinator's to pass on
        self.assertNotIn("text of r2", text)  # another thread's reply
        self.assertEqual(an.my_thread(), "cmsg_T1")

    def test_roles_come_from_the_wake(self) -> None:
        self.assertEqual(an.learn_role(self.wake()), ("coordinator", None))
        self.assertEqual(an.learn_role(self.wake(thread="cmsg_T1")), ("thread", "cmsg_T1"))
        relay = '<wake reason="thread-activity"><project id="x"><thread ts="cmsg_T1"><message>'
        self.assertEqual(an.learn_role(relay), ("coordinator", None))
        self.assertEqual(an.learn_role("<coordinator-relay>...</coordinator-relay>"), (None, None))

    def test_tool_calls_deliver_only_urgent(self) -> None:
        self.as_project(WMFB, role="coordinator")
        self.board = board(item("n1", [WMFB]), item("u1", [WMFB], urgent=True))
        text = self.run_hook("PostToolUse")["hookSpecificOutput"]["additionalContext"]
        self.assertIn("URGENT", text)
        self.assertNotIn("text of n1", text)
        self.assertIn("text of n1", self.run_hook("UserPromptSubmit", "")["hookSpecificOutput"]["additionalContext"])

    def test_nothing_new_prints_nothing(self) -> None:
        self.as_project(WMFB)
        self.assertIsNone(self.run_hook("PostToolUse"))
        self.board = board(item("old", [WMFB], age=dt.timedelta(days=2)))
        self.assertIsNone(self.run_hook("UserPromptSubmit", ""))

    def test_unknown_sessions_get_only_urgent_all_items(self) -> None:
        self.board = board(item("a1", [WMFB], urgent=True), item("a3", ["all"]), item("a4", ["all"], urgent=True))
        text = self.run_hook("UserPromptSubmit", "no wake tag")["hookSpecificOutput"]["additionalContext"]
        self.assertIn("text of a4", text)
        self.assertNotIn("text of a1", text)
        self.assertNotIn("text of a3", text)

    def test_a_wake_name_renames_but_a_thread_start_name_does_not(self) -> None:
        self.run_hook("UserPromptSubmit", self.wake(WMFB, "world-model FB v2"))
        record, subject = self.mail[-1]
        self.assertEqual((record["kind"], record["id"], record["name"]), ("project", WMFB, "world-model FB v2"))
        self.assertEqual(subject, "project rename world-model FB -> world-model FB v2")
        n = len(self.mail)
        self.run_hook("UserPromptSubmit", 'Project: "SuperMimic" (id: chan_01WorldModelFBxxxxxxxx)')
        self.assertEqual(len(self.mail), n)

    def test_a_broken_board_stays_silent(self) -> None:
        for err in (an.AnnounceError("down"), ValueError("html page"), KeyError("access_token")):
            an.load_board.side_effect = err
            self.assertIsNone(self.run_hook("UserPromptSubmit", self.wake()))
            self.assertIsNone(an.check_verb("run"))

    def test_expired_items_are_archived_once_an_hour(self) -> None:
        self.as_project(WMFB)
        self.board = board(item("old", [WMFB], age=dt.timedelta(days=2)), item("new", [WMFB]))
        self.run_hook("PostToolUse")
        self.assertEqual(self.archived, [["m-old"]])
        self.run_hook("PostToolUse")
        self.assertEqual(len(self.archived), 1)


class TestBlocking(Base):
    def test_blocks_until_acked_or_timed_out(self) -> None:
        self.as_project(WMFB)
        self.board = board(item("b1", [WMFB], block=["run"], block_for=dt.timedelta(minutes=30)))
        self.assertIn("blocked by an announcement", an.check_verb("run"))
        self.assertIsNone(an.check_verb("test"))
        self.assertIsNone(an.check_verb("announce"))
        self.board["acks"] = [f"b1/{WMFB}"]
        self.assertIsNone(an.check_verb("run"))
        self.board = board(
            item("b2", [WMFB], block=["run"], block_for=dt.timedelta(minutes=30), age=dt.timedelta(hours=1))
        )
        self.assertIsNone(an.check_verb("run"))

    def test_other_projects_and_unknown_callers_are_not_blocked(self) -> None:
        self.board = board(item("b1", [WMFB], block=["run"], block_for=dt.timedelta(minutes=30)))
        self.assertIsNone(an.check_verb("run"))
        self.as_project(BFM)
        self.assertIsNone(an.check_verb("run"))

    def test_ack_writes_one_marker(self) -> None:
        self.as_project(WMFB, "world-model FB")
        self.board = board(item("b1", [WMFB], block=["run"], block_for=dt.timedelta(minutes=30)))
        an.ack(argparse.Namespace(id="b1"))
        record, subject = self.mail[-1]
        self.assertEqual((record["kind"], record["item"], record["by"]), ("ack", "b1", WMFB))
        self.assertEqual(subject, "ack b1 by world-model FB")


class TestInbox(Base):
    """A coordinator has no hook, so it checks its inbox each turn with --project and acks what it has acted on."""

    def inbox(self, project: str | None = "infra") -> str:
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.inbox(argparse.Namespace(project=project))
        return out.getvalue()

    def test_lists_unacked_items_to_the_project_only(self) -> None:
        self.board = board(
            item("i1", [INFRA], frm=WMFB),
            item("i2", [INFRA], frm=WMFB),
            item("i3", [BFM], frm=WMFB),
            item("i4", [INFRA], frm=WMFB, age=dt.timedelta(days=2)),
            acks=["i2/" + INFRA],
        )
        text = self.inbox()
        self.assertIn("announcement i1 from world-model FB", text)
        self.assertNotIn("i2", text.replace(f"--project {INFRA}", ""))
        self.assertNotIn("i3", text)
        self.assertNotIn("i4", text)
        self.assertIn(f"pls-announce ack <id> --project {INFRA}", text)

    def test_silent_when_empty_and_refuses_without_a_project(self) -> None:
        self.assertEqual(self.inbox(), "")
        with self.assertRaisesRegex(an.AnnounceError, "--project"):
            self.inbox(None)

    def test_ack_by_project_flag(self) -> None:
        self.board = board(item("i1", [INFRA], frm=WMFB))
        an.ack(argparse.Namespace(id="i1", project=INFRA))
        self.assertEqual(self.mail[-1][0]["by"], INFRA)

    def test_an_ack_leaves_the_inbox_at_once(self) -> None:
        self.board = board(item("i1", [INFRA], frm=WMFB))
        an.ack(argparse.Namespace(id="i1", project=INFRA))
        self.assertEqual(self.inbox(INFRA), "")

    def test_watch_returns_once_mail_lands(self) -> None:
        polls = []

        def sleep(_: float) -> None:
            polls.append(1)
            if len(polls) == 2:
                self.board["items"]["i1"] = item("i1", [INFRA], frm=WMFB)

        args = an._subparser("watch").parse_args(["--project", INFRA])
        with (
            mock.patch.object(an.time, "sleep", side_effect=sleep),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            an.watch(args)
        self.assertEqual(len(polls), 2)
        self.assertIn("announcement i1", out.getvalue())

    def test_watch_stamps_a_heartbeat_and_caps_its_timeout(self) -> None:
        self.board = board(item("i1", [INFRA], frm=WMFB))
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            an.watch(an._subparser("watch").parse_args(["--project", INFRA]))
        self.assertEqual(self.mail[0][0]["kind"], "alive")
        self.assertTrue(an.mailbox_live(self.board, INFRA))
        with self.assertRaisesRegex(an.AnnounceError, "at most"):
            an.watch(an._subparser("watch").parse_args(["--project", INFRA, "--timeout", "3h"]))

    def test_send_warns_when_the_receiver_has_no_live_mailbox(self) -> None:
        self.as_project(INFRA, "infra")
        stale = an.stamp(an.now() - dt.timedelta(hours=3))
        self.board["projects"] = {**PROJECTS, WMFB: {"name": "world-model FB", "alive": stale}}
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.send(an.parser().parse_args(["--to", "world-model FB", "hi"]))
        self.assertIn("world-model FB has no live mailbox", out.getvalue())

    def test_watch_times_out_with_code_3(self) -> None:
        args = an._subparser("watch").parse_args(["--project", INFRA, "--timeout", "1m"])
        clock = iter([0.0, 30.0, 61.0])
        with (
            mock.patch.object(an.time, "time", side_effect=lambda: next(clock)),
            mock.patch.object(an.time, "sleep"),
            mock.patch("sys.stdout", new_callable=io.StringIO),
            self.assertRaises(SystemExit) as stop,
        ):
            an.watch(args)
        self.assertEqual(stop.exception.code, 3)

    def test_reply_acks_the_item(self) -> None:
        self.board = board(item("i1", [INFRA], frm=WMFB))
        args = an._subparser("reply").parse_args(["i1", "--project", "infra", "done"])
        an.reply(args)
        kinds = [(r["kind"], r.get("from"), r.get("by")) for r, _ in self.mail]
        self.assertEqual(kinds, [("item", INFRA, None), ("ack", None, INFRA)])


class TestBoard(unittest.TestCase):
    def test_build_from_mail_records(self) -> None:
        recs = [
            {"kind": "project", "id": WMFB, "name": "SuperMimic", "created": "2026-12-01T00:00:00Z"},
            {"kind": "project", "id": WMFB, "name": "world-model FB", "created": "2026-12-11T00:00:00Z"},
            {"kind": "item", "id": "a1", "created": "2026-12-11T01:00:00Z"},
            {"kind": "ack", "item": "a1", "by": BFM, "created": "2026-12-11T02:00:00Z"},
            None,
        ]
        recs.append({"kind": "alive", "id": WMFB, "created": "2026-12-11T03:00:00Z"})
        b = an.build(recs)
        self.assertEqual(b["projects"][WMFB]["name"], "world-model FB")
        self.assertEqual(b["projects"][WMFB]["alive"], "2026-12-11T03:00:00Z")
        self.assertEqual(list(b["items"]), ["a1"])
        self.assertEqual(b["acks"], [f"a1/{BFM}"])

    def test_record_round_trips_through_a_real_mail(self) -> None:
        rec = {"kind": "item", "id": "a1", "text": "héllo " * 80, "to": [WMFB]}
        wire = an.compose(rec, "subject", "body", "board@example.com").as_bytes()
        parsed = email.message_from_bytes(wire, policy=email.policy.default)
        headers = {k.lower(): v for k, v in parsed.items()}
        self.assertTrue(all(len(line) <= 78 for line in wire.decode().splitlines()))
        self.assertEqual(an.parse_record(headers), rec)
        msg = {"threadId": "t1", "payload": {"headers": [{"name": k, "value": v} for k, v in parsed.items()]}}
        with mock.patch.object(an, "gmail", return_value=msg):
            self.assertEqual(an._record("m1"), {**rec, "_mid": "m1", "_thread": "t1", "_subject": "[pls] subject"})
        with mock.patch.object(an, "gmail", return_value={"payload": {"headers": []}}):
            self.assertIsNone(an._record("m2"))

    def test_mail_addresses_carry_each_project(self) -> None:
        msg = an.compose({}, "s", "b", "board@example.com", (BFM, "manipulation BFM"), ((WMFB, "world-model FB"),))
        self.assertEqual(msg["From"], f"manipulation BFM <board+{BFM}@example.com>")
        self.assertEqual(msg["To"], f"world-model FB <board+{WMFB}@example.com>")
        self.assertEqual(an.compose({}, "s", "b", "board@example.com")["To"], "board@example.com")

    def test_a_cold_cache_fills_over_several_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(an, "CACHE", Path(tmp)):
            ids = [f"m{i:03d}" for i in range(an.FETCH_CAP + 5)]
            with (
                mock.patch.object(an, "_list_ids", side_effect=lambda q, limit=500: ids if "newer" in q else []),
                mock.patch.object(an, "_record", side_effect=lambda mid: None) as rec,
            ):
                an.load_board()
                self.assertEqual(rec.call_count, an.FETCH_CAP)
                an.load_board()  # not throttled: the rest is still owed
                self.assertEqual(rec.call_count, len(ids))

    def test_a_cold_cache_reads_project_names_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(an, "CACHE", Path(tmp)):
            names = ["p1", "p2"]
            items = [f"m{i:03d}" for i in range(an.FETCH_CAP + 5)]
            lists = {"project": names, "newer": items + names}
            with (
                mock.patch.object(
                    an, "_list_ids", side_effect=lambda q, limit=500: next((v for k, v in lists.items() if k in q), [])
                ),
                mock.patch.object(an, "_record", side_effect=lambda mid: None) as rec,
            ):
                an.load_board()
            self.assertEqual([c.args[0] for c in rec.call_args_list[:2]], names)

    def test_own_recent_sends_survive_a_lagging_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(an, "CACHE", Path(tmp)):
            old = {"kind": "ack", "item": "a0", "by": BFM, "created": an.stamp(an.now() - dt.timedelta(hours=1))}
            new = {"kind": "ack", "item": "a1", "by": BFM, "created": an.stamp(an.now())}
            an._write_json(Path(tmp) / "board.json", {"fetched": 0, "records": {"m0": old, "m1": new}})
            with mock.patch.object(an, "_list_ids", return_value=[]):
                self.assertEqual(an.load_board()["acks"], [f"a1/{BFM}"])


class TestInstallHook(Base):
    def test_a_broken_settings_file_is_left_alone(self) -> None:
        path = Path(self.tmp.name) / "settings.json"
        path.write_text('{"model": "x",}')
        with self.assertRaisesRegex(an.AnnounceError, "doesn't parse"):
            an.install_hook(argparse.Namespace(settings=str(path)))
        self.assertEqual(path.read_text(), '{"model": "x",}')

    def test_idempotent_and_keeps_other_hooks(self) -> None:
        path = Path(self.tmp.name) / "settings.json"
        other = {"type": "command", "command": "echo other"}
        path.write_text(json.dumps({"hooks": {"PostToolUse": [{"hooks": [other]}]}, "model": "x"}))
        for _ in range(2):
            an.install_hook(argparse.Namespace(settings=str(path)))
        s = json.loads(path.read_text())
        self.assertEqual(s["model"], "x")
        self.assertEqual(len(s["hooks"]["UserPromptSubmit"]), 1)
        self.assertEqual(s["hooks"]["PostToolUse"][0]["hooks"], [other])
        self.assertEqual(len(s["hooks"]["PostToolUse"]), 2)


if __name__ == "__main__":
    unittest.main()
