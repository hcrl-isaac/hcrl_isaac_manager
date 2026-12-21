"""`pls announce` (src/hcrl_cli/announce.py): addressing, validation, the inbox and the Mailbox's watch.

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
        "urgent": urgent,
        "why": "bundles move at 14:00, runs reading them fail" if urgent else None,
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
        "projects": {pid: dict(p) for pid, p in PROJECTS.items()},
    }


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (mock.patch.object(an, "CACHE", Path(self.tmp.name)), mock.patch.dict(os.environ)):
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

    def as_project(self, pid: str) -> None:
        os.environ["PLS_PROJECT"] = pid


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

    def test_identity_from_the_flag_or_pls_project(self) -> None:
        self.assertEqual(an.identity(), (None, None))
        self.as_project(INFRA)
        self.assertEqual(an.identity(), (INFRA, None))
        self.assertEqual(an.identity("manipulation BFM"), (BFM, "manipulation BFM"))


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
        self.as_project(INFRA)
        it, message = self.send("--to", "world-model FB", "bundles renamed")
        self.assertEqual((it["from"], it["to"], it["urgent"]), (INFRA, [WMFB], False))
        self.assertEqual(an.parse_stamp(it["expires"]) - an.parse_stamp(it["created"]), dt.timedelta(days=1))
        self.assertEqual(message, "infra -> world-model FB: bundles renamed")

    def test_a_repeat_within_minutes_is_not_sent_again(self) -> None:
        self.as_project(INFRA)
        self.send("--to", "world-model FB", "bundles renamed")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.send(an.parser().parse_args(["--to", "world-model FB", "bundles renamed"]))
        self.assertEqual(len(self.mail), 1)
        self.assertIn("already sent", out.getvalue())

    def test_urgent_needs_a_real_why(self) -> None:
        self.as_project(INFRA)
        for argv in (["--urgent"], ["--urgent", "--why", "soon"]):
            with self.assertRaisesRegex(an.AnnounceError, "needs --why"):
                self.send("--to", "infra", *argv, "x")
        with self.assertRaisesRegex(an.AnnounceError, "goes with --urgent"):
            self.send("--to", "infra", "--why", "a long enough reason to matter", "x")

    def test_expiry_is_capped(self) -> None:
        self.as_project(INFRA)
        with self.assertRaisesRegex(an.AnnounceError, "at most 14d"):
            self.send("--to", "all", "--expires", "15d", "x")

    def test_empty_text_is_refused(self) -> None:
        self.as_project(INFRA)
        with self.assertRaisesRegex(an.AnnounceError, "text is empty"):
            self.send("--to", "all", "  ")

    def test_unknown_sender_is_refused(self) -> None:
        with self.assertRaisesRegex(an.AnnounceError, "can't tell which project"):
            self.send("--to", "all", "x")


class TestInbox(Base):
    """A Mailbox thread waits on the project's inbox with watch and acks each item it has posted."""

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
        self.as_project(INFRA)
        stale = an.stamp(an.now() - dt.timedelta(hours=3))
        self.board["projects"] = {**PROJECTS, WMFB: {"name": "world-model FB", "alive": stale}}
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.send(an.parser().parse_args(["--to", "world-model FB", "hi"]))
        self.assertIn("world-model FB has no live Mailbox thread", out.getvalue())

    def test_watch_stops_on_a_refused_sign_in(self) -> None:
        calls = []

        def board(max_age: float = an.REFRESH_S) -> dict:
            calls.append(1)
            if len(calls) > 1:
                raise an.AnnounceError(f"HTTP 401\n{an.REAUTH}")
            return self.board

        an.load_board.side_effect = board
        with mock.patch.object(an.time, "sleep"), self.assertRaisesRegex(an.AnnounceError, "pls announce auth"):
            an.watch(an._subparser("watch").parse_args(["--project", INFRA]))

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

    def test_watch_registers_its_name_and_archives_expired_items(self) -> None:
        self.board = board(item("old", [INFRA], frm=WMFB, age=dt.timedelta(days=2)), item("i1", [INFRA], frm=WMFB))
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            an.watch(an._subparser("watch").parse_args(["--project", INFRA, "--name", "infra v2"]))
            an.watch(an._subparser("watch").parse_args(["--project", INFRA, "--name", "infra v2"]))
        record, subject = self.mail[0]
        self.assertEqual((record["kind"], record["name"]), ("project", "infra v2"))
        self.assertEqual(subject, "project rename infra -> infra v2")
        self.assertEqual([r["kind"] for r, _ in self.mail].count("project"), 1)
        self.assertEqual(self.archived, [["m-old"]])  # once an hour per machine

    def test_ack_writes_one_marker(self) -> None:
        self.as_project(WMFB)
        self.board = board(item("b1", [WMFB]))
        an.ack(argparse.Namespace(id="b1"))
        record, subject = self.mail[-1]
        self.assertEqual((record["kind"], record["item"], record["by"]), ("ack", "b1", WMFB))
        self.assertEqual(subject, "ack b1 by world-model FB")

    def test_reply_acks_the_item(self) -> None:
        self.board = board(item("i1", [INFRA], frm=WMFB))
        args = an._subparser("reply").parse_args(["i1", "--project", "infra", "done"])
        an.reply(args)
        kinds = [(r["kind"], r.get("from"), r.get("by")) for r, _ in self.mail]
        self.assertEqual(kinds, [("item", INFRA, None), ("ack", None, INFRA)])


class TestAuth(Base):
    def test_reuses_the_saved_client_and_refuses_without_one(self) -> None:
        args = an._subparser("auth").parse_args([])
        with (
            mock.patch.object(an, "credentials", side_effect=an.AnnounceError("none")),
            self.assertRaisesRegex(an.AnnounceError, "pass --client-id"),
        ):
            an.auth(args)

        def server(addr: object, handler: type) -> object:
            def handle_request() -> None:  # the browser comes back with a code
                h = object.__new__(handler)
                h.path, h.wfile = "/?code=c1&state=st", io.BytesIO()
                h.send_response = h.end_headers = lambda *a: None
                h.do_GET()

            return mock.Mock(server_port=1, handle_request=handle_request)

        forms, opened, cred = [], [], Path(self.tmp.name) / "gmail.json"
        saved = {"client_id": "cid", "client_secret": "cs", "refresh_token": "old"}
        with (
            mock.patch.object(an, "credentials", return_value=saved),
            mock.patch.object(an, "CRED_FILE", cred),
            mock.patch.object(
                an, "_http", side_effect=lambda *a, form, **k: forms.append(form) or {"refresh_token": "new"}
            ),
            mock.patch.object(an.webbrowser, "open", side_effect=opened.append),
            mock.patch.object(an.secrets, "token_urlsafe", return_value="st"),
            mock.patch.object(an.http.server, "HTTPServer", side_effect=server),
            mock.patch.object(an.select, "select", return_value=([], [], [])),
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            an.auth(args)
        self.assertIn("client_id=cid", opened[0])
        self.assertEqual([(f["client_id"], f["client_secret"], f["code"]) for f in forms], [("cid", "cs", "c1")])
        self.assertEqual(json.loads(cred.read_text())["refresh_token"], "new")

    def test_a_pasted_address_finishes_the_sign_in(self) -> None:
        saved = {"client_id": "cid", "client_secret": "cs", "refresh_token": "old"}
        forms, cred = [], Path(self.tmp.name) / "gmail.json"
        stdin = io.StringIO("\nhttp://127.0.0.1:1/?state=st&code=c2&scope=x\n")
        with (
            mock.patch.object(an, "credentials", return_value=saved),
            mock.patch.object(an, "CRED_FILE", cred),
            mock.patch.object(
                an, "_http", side_effect=lambda *a, form, **k: forms.append(form) or {"refresh_token": "n"}
            ),
            mock.patch.object(an.webbrowser, "open") as browser,
            mock.patch.dict(os.environ, {"DISPLAY": ""}),
            mock.patch.object(an.sys, "platform", "linux"),
            mock.patch.object(an.secrets, "token_urlsafe", return_value="st"),
            mock.patch.object(an.http.server, "HTTPServer", return_value=mock.Mock(server_port=1)),
            mock.patch.object(an.threading, "Thread"),
            mock.patch.object(an.select, "select", return_value=([stdin], [], [])),
            mock.patch.object(an.sys, "stdin", stdin),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            an.auth(an._subparser("auth").parse_args([]))
        browser.assert_not_called()  # no screen: a console browser would take the terminal
        self.assertEqual(forms[0]["code"], "c2")


class TestRefusedSignIn(unittest.TestCase):
    def test_a_revoked_grant_or_a_401_says_to_sign_in_again(self) -> None:
        creds = {"client_id": "c", "client_secret": "s", "refresh_token": "r"}
        grant = an.AnnounceError('[announce] POST token: HTTP 400 b\'{"error": "invalid_grant"}\'')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(an, "CACHE", Path(tmp)):
            with (
                mock.patch.object(an, "credentials", return_value=creds),
                mock.patch.object(an, "_http", side_effect=grant),
                self.assertRaisesRegex(an.AnnounceError, "pls announce auth"),
            ):
                an.access_token()
            token = Path(tmp) / "token.json"
            an._write_json(token, {"token": "t", "expires": an.time.time() + 3600})
            with (
                mock.patch.object(an, "_http", side_effect=an.AnnounceError("[announce] GET x: HTTP 401 b''")),
                self.assertRaisesRegex(an.AnnounceError, "pls announce auth"),
            ):
                an.gmail("profile")
            self.assertFalse(token.exists())
            with (
                mock.patch.object(an, "_http", side_effect=an.AnnounceError("[announce] GET x: HTTP 500 b''")),
                mock.patch.object(an, "access_token", return_value="t"),
                self.assertRaises(an.AnnounceError) as other,
            ):
                an.gmail("profile")
            self.assertNotIn("pls announce auth", str(other.exception))


class TestOldHook(Base):
    def test_a_leftover_hook_entry_prints_nothing_and_succeeds(self) -> None:
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            an.main(["hook"])
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.mail, [])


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


if __name__ == "__main__":
    unittest.main()
