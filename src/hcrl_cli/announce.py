"""`pls announce`: announcements between claude.ai projects, delivered by each project's Mailbox thread (`watch`).

Announcements, acks and project names are emails in a dedicated Gmail inbox, sent and read through the Gmail API
(reachable from cloud threads, unlike mail ports), so the inbox is also the readable board. Standard library only:
cloud threads run it without the ilab venv (`python3 -m hcrl_cli.announce` with `src/` on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import difflib
import http.server
import json
import os
import re
import secrets
import select
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Any

GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
SCOPE = "https://www.googleapis.com/auth/gmail.modify"  # send, read, and archive expired items
BOARD_URL = "https://mail.google.com"
CRED_FILE = Path.home() / ".config" / "pls-announce" / "gmail.json"
CRED_ENV = ("PLS_ANNOUNCE_GMAIL_CLIENT_ID", "PLS_ANNOUNCE_GMAIL_CLIENT_SECRET", "PLS_ANNOUNCE_GMAIL_REFRESH_TOKEN")
CACHE = Path(os.environ.get("PLS_ANNOUNCE_CACHE", Path.home() / ".cache" / "pls-announce"))
HEADER = "X-Pls-Announce"  # the record, base64 in numbered headers short enough never to be folded
HEADER_CHUNK = 60
FETCH_CAP = 25  # uncached mails read per refresh, so a cold cache fills over a few calls
SUBJECT_TAG = "[pls]"
REFRESH_S = 60  # a cached board is read from Gmail again after a minute
HTTP_TIMEOUT_S = 8
DEFAULT_EXPIRES, MAX_EXPIRES = dt.timedelta(days=1), dt.timedelta(days=14)
MAILBOX_BEAT = dt.timedelta(minutes=110)  # a mailbox re-arms `watch` within this, under the 2 h background-task cap
MIN_WHY = 20  # characters: a --why must name what breaks or is wasted
ALL = "all"
PROJECT_ID = re.compile(r"\bchan_[A-Za-z0-9]{10,}\b")
Party = tuple[str, str]  # (project id, name)
DURATION = re.compile(r"^(\d+)([mhd])$")
UNITS = {"m": "minutes", "h": "hours", "d": "days"}
UTC = dt.timezone(dt.timedelta(0))  # not dt.UTC: Mailbox threads run it on hcrl2's system Python 3.10


REAUTH = (
    "[announce] the board's Gmail sign-in was refused (expired or revoked): run `pls announce auth` on hcrl2, then "
    "update PLS_ANNOUNCE_GMAIL_REFRESH_TOKEN in the cloud environment"
)


class AnnounceError(Exception):
    """A refusal shown to the caller as is."""


# ---- time and names


def now() -> dt.datetime:
    return dt.datetime.now(UTC)


def stamp(t: dt.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_stamp(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def parse_duration(s: str) -> dt.timedelta:
    """`30m`, `1h`, `2d` -> a timedelta."""
    m = DURATION.match(s.strip())
    if not m:
        raise AnnounceError(f"[announce] {s!r} is not a duration like 30m, 1h or 2d")
    return dt.timedelta(**{UNITS[m.group(2)]: int(m.group(1))})


def norm(name: str) -> str:
    """Names match ignoring case, spaces, dashes and underscores."""
    return re.sub(r"[\s_-]+", "", name).lower()


def resolve(target: str, projects: dict[str, dict]) -> str:
    """A `--to` value -> a project id or `all`.

    Args:
        target: A project name as the app shows it (case and spaces ignored), a project id, or `all`.
        projects: Known projects, id -> {"name": ...}.

    Returns:
        The project id, or `all`; raises AnnounceError naming the nearest name when nothing matches.
    """
    if target.lower() == ALL:
        return ALL
    if PROJECT_ID.fullmatch(target):
        return target
    hits = [pid for pid, p in projects.items() if norm(p.get("name", "")) == norm(target)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise AnnounceError(f"[announce] {len(hits)} projects are named {target!r}; give the id: {', '.join(hits)}")
    names = [p.get("name", "") for p in projects.values()]
    near = difflib.get_close_matches(target, names, n=1, cutoff=0.5)
    hint = f'; did you mean "{near[0]}"?' if near else ""
    raise AnnounceError(f'[announce] no project "{target}"{hint} (pls announce projects lists them)')


def name_of(pid: str, projects: dict[str, dict]) -> str:
    return ALL if pid == ALL else projects.get(pid, {}).get("name") or pid


# ---- files


def _read_json(path: Path, default: object) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value: object, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1))
    if mode is not None:
        tmp.chmod(mode)
    tmp.replace(path)


def _log(msg: str) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / "announce.log", "a") as f:
            f.write(f"{stamp(now())} {msg}\n")
    except OSError:
        pass


# ---- Gmail


def credentials() -> dict[str, str]:
    """Client id, secret and refresh token: from the PLS_ANNOUNCE_GMAIL_* secrets, else `pls announce auth`'s file."""
    if all(os.environ.get(k) for k in CRED_ENV):
        return dict(
            zip(("client_id", "client_secret", "refresh_token"), (os.environ[k] for k in CRED_ENV), strict=True)
        )
    creds = _read_json(CRED_FILE, None)
    if not creds:
        raise AnnounceError(
            "[announce] no Gmail credentials: set the PLS_ANNOUNCE_GMAIL_* secrets, or run pls announce auth"
        )
    return creds


def _http(url: str, method: str = "GET", body: dict | None = None, form: dict | None = None, token: str = "") -> dict:
    data, headers = None, {}
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    elif form is not None:
        data, headers["Content-Type"] = urllib.parse.urlencode(form).encode(), "application/x-www-form-urlencoded"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise AnnounceError(f"[announce] {method} {url.split('?')[0]}: HTTP {e.code} {e.read()[:300]!r}") from e
    except (OSError, ValueError) as e:
        raise AnnounceError(f"[announce] {method} {url.split('?')[0]}: {e}") from e
    return json.loads(raw) if raw.strip() else {}


def access_token() -> str:
    """A Gmail access token, refreshed when the cached one has under five minutes left."""
    path = CACHE / "token.json"
    cached = _read_json(path, {})
    if cached.get("expires", 0) - time.time() > 300:
        return cached["token"]
    c = credentials()
    form = {k: c[k] for k in ("client_id", "client_secret", "refresh_token")} | {"grant_type": "refresh_token"}
    try:
        r = _http(TOKEN_URL, "POST", form=form)
    except AnnounceError as e:
        if "invalid_grant" in str(e):
            raise AnnounceError(f"{e}\n{REAUTH}") from e
        raise
    _write_json(path, {"token": r["access_token"], "expires": time.time() + r.get("expires_in", 3600)}, mode=0o600)
    return r["access_token"]


def gmail(path: str, method: str = "GET", body: dict | None = None, **params: Any) -> dict:
    query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
    try:
        return _http(f"{GMAIL}/{path}{query}", method, body=body, token=access_token())
    except AnnounceError as e:
        if "HTTP 401" not in str(e):
            raise
        (CACHE / "token.json").unlink(missing_ok=True)  # the next call refreshes, or names the revoked grant
        raise AnnounceError(f"{e}\n{REAUTH}") from e


def tagged(address: str, pid: str, name: str) -> str:
    """The board address plus-tagged with a project id and shown under its name, so Gmail can filter by project."""
    local, _, domain = address.partition("@")
    return formataddr((name, f"{local}+{pid}@{domain}"))


def compose(
    record: dict, subject: str, text: str, address: str, sender: Party | None = None, to: tuple[Party, ...] = ()
) -> EmailMessage:
    """The mail for `record`: a readable subject and body, the record itself in numbered headers.

    Args:
        record: The item, ack or project record.
        subject: The subject after the `[pls]` tag.
        text: The readable body.
        address: The board inbox; every mail goes from and to it, plus-tagged per project.
        sender: (project id, name) of the sending project, if known.
        to: (project id, name) of each receiving project.

    Returns:
        The mail.
    """
    msg = EmailMessage()
    msg["From"] = tagged(address, *sender) if sender else address
    msg["To"] = ", ".join(tagged(address, *t) for t in to) if to else address
    msg["Subject"] = f"{SUBJECT_TAG} {subject}"
    raw = base64.urlsafe_b64encode(json.dumps(record).encode()).decode()
    for i in range(0, len(raw), HEADER_CHUNK):
        msg[f"{HEADER}-{i // HEADER_CHUNK:03d}"] = raw[i : i + HEADER_CHUNK]
    msg.set_content(text)
    return msg


def parse_record(headers: dict[str, str]) -> dict | None:
    """The record from a mail's headers (names lowercased), or None for a mail that isn't ours."""
    prefix = HEADER.lower() + "-"
    parts = sorted((k, v) for k, v in headers.items() if k.startswith(prefix))
    if not parts:
        return None
    raw = "".join(v.strip() for _, v in parts)
    try:
        rec = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
    except ValueError:
        return None
    return rec if isinstance(rec, dict) else None


def post(
    record: dict,
    subject: str,
    text: str,
    thread: str | None = None,
    inbox: bool = True,
    sender: Party | None = None,
    to: tuple[Party, ...] = (),
) -> str:
    """Email `record` to the board inbox.

    Args:
        record: The item, ack or project record.
        subject: The subject after the `[pls]` tag; the board's log line.
        text: The readable body.
        thread: Gmail thread to reply in (an ack goes in its item's thread).
        inbox: False files the mail away at once (acks, names), so the inbox holds live items.
        sender: (project id, name) of the sending project, for the From line.
        to: (project id, name) of each receiving project, for the To line.

    Returns:
        The Gmail message id.
    """
    me = _read_json(CACHE / "address.json", None) or gmail("profile")["emailAddress"]
    _write_json(CACHE / "address.json", me)
    body = {"raw": base64.urlsafe_b64encode(compose(record, subject, text, me, sender, to).as_bytes()).decode()}
    if thread:
        body["threadId"] = thread
    sent = gmail("messages/send", "POST", body)
    if not inbox:
        gmail(f"messages/{sent['id']}/modify", "POST", {"removeLabelIds": ["INBOX", "UNREAD"]})
    return sent["id"]


def archive(message_ids: list[str]) -> None:
    """Take expired items out of the inbox, so the inbox shows what is live; the mail itself stays."""
    if message_ids:
        gmail("messages/batchModify", "POST", {"ids": message_ids, "removeLabelIds": ["INBOX"]})


def _list_ids(q: str, limit: int = 500) -> list[str]:
    ids, page = [], None
    while len(ids) < limit:
        r = gmail("messages", q=q, maxResults=min(100, limit - len(ids)), **({"pageToken": page} if page else {}))
        ids += [m["id"] for m in r.get("messages", [])]
        if not (page := r.get("nextPageToken")):
            break
    return ids


def _record(mid: str) -> dict | None:
    m = gmail(f"messages/{mid}", format="metadata")
    headers = {h["name"].lower(): h["value"] for h in m.get("payload", {}).get("headers", [])}
    rec = parse_record(headers)
    if rec is None:
        return None  # a stray mail, not ours
    rec.update(_mid=mid, _thread=m.get("threadId"), _subject=headers.get("subject", ""))
    return rec


# ---- the board: the inbox's records, cached per machine


def load_board(max_age: float = REFRESH_S) -> dict:
    """Items, acks and project names, from the per-machine cache or Gmail.

    Args:
        max_age: Seconds a cached board stays good; 0 reads Gmail now.

    Returns:
        {"records", "items", "acks", "projects", "fetched"}; at most FETCH_CAP new mails are read per call.
    """
    path = CACHE / "board.json"
    board = _read_json(path, {"fetched": 0, "records": {}, "items": {}, "acks": [], "projects": {}})
    if time.time() - board["fetched"] < max_age:
        return board
    board["fetched"] = time.time()  # a failed fetch also waits out the interval, so an outage costs one try a minute
    _write_json(path, board)
    q = f'subject:"{SUBJECT_TAG}"'
    names = set(_list_ids(f'{q} subject:"project"', 200))
    ids = names | set(_list_ids(f"{q} newer_than:{MAX_EXPIRES.days + 1}d"))
    ids |= set(_list_ids(f'{q} subject:"mailbox" newer_than:1d', 100))
    fresh = stamp(now() - dt.timedelta(minutes=10))  # Gmail search can lag this machine's own sends by minutes
    records = {mid: r for mid, r in board["records"].items() if mid in ids or (r and r.get("created", "") > fresh)}
    todo = sorted(names - set(records)) + sorted(ids - names - set(records), reverse=True)  # names label the rest
    for n, mid in enumerate(todo):  # mail never changes: each is fetched once
        if n >= FETCH_CAP:
            board["fetched"] = 0  # the rest come on the next call
            break
        records[mid] = _record(mid)
    board["records"] = records
    board.update(build(records.values()))
    _write_json(path, board)
    return board


def build(records: Any) -> dict:
    """Items by id, ack keys (`<item>/<project>`) and the latest name per project, from mail records."""
    items, acks, projects = {}, [], {}
    for r in sorted((r for r in records if r), key=lambda r: r.get("created", "")):
        if r.get("kind") == "item":
            items[r["id"]] = r
        elif r.get("kind") == "ack":
            acks.append(f"{r['item']}/{r['by']}")
        elif r.get("kind") == "project":
            projects[r["id"]] = {**projects.get(r["id"], {}), "name": r["name"], "updated": r["created"]}
        elif r.get("kind") == "alive":
            projects.setdefault(r["id"], {})["alive"] = r["created"]
    return {"items": items, "acks": acks, "projects": projects}


def acked(board: dict, iid: str, pid: str) -> bool:
    return f"{iid}/{pid}" in board["acks"]


def live(item: dict, at: dt.datetime | None = None) -> bool:
    return parse_stamp(item["expires"]) > (at or now())


def for_project(board: dict, pid: str | None) -> list[dict]:
    """Live items addressed to a project or to everyone, oldest first, never the project's own unless sent to itself.

    Args:
        board: As load_board returns it.
        pid: The project id, or None for a caller whose project is unknown (it gets only `all` items).

    Returns:
        The items.
    """
    out = [
        it
        for it in board["items"].values()
        if live(it)
        and (ALL in it["to"] or (pid is not None and pid in it["to"]))
        and (it["from"] != pid or pid in it["to"])  # a run's watch announces to its own project
    ]
    return sorted(out, key=lambda it: it["created"])


# ---- who this is


def identity(project: str | None = None) -> tuple[str | None, str | None]:
    """The caller's project.

    Args:
        project: A `--project` id or name, which wins over PLS_PROJECT.

    Returns:
        (project id, name as given); Nones when neither is set.
    """
    env = (project or os.environ.get("PLS_PROJECT", "")).strip()
    if not env:
        return None, None
    if PROJECT_ID.fullmatch(env):
        return env, None
    board = _safe_board()
    return (resolve(env, board["projects"]) if board else None), env


def _safe_board(max_age: float = REFRESH_S) -> dict | None:
    """The board, or None when it can't be read (logged), for steps that must not fail their caller."""
    try:
        return load_board(max_age)
    except Exception as e:
        _log(f"{type(e).__name__}: {e}")
        return None


# ---- rendering


def render(it: dict, projects: dict[str, dict]) -> str:
    head = f"[announcement {it['id']} from {name_of(it['from'], projects)}"
    if it.get("urgent"):
        head += f", URGENT: {it['why']}"
    lines = [head + "]", it["text"]]
    if it.get("urgent"):
        lines.append(f"Ack once your project has acted on it: pls announce ack {it['id']}")
    return "\n".join(lines)


def deliver(items: list[dict], projects: dict[str, dict]) -> str:
    if not items:
        return ""
    head = (
        f"Cross-project announcement{'s' if len(items) > 1 else ''} (pls announce inbox). "
        "Act on it if it affects your work, and tell the person if it changes what they asked for. A coordinator "
        "passes an item on to the threads it concerns."
    )
    return head + "\n\n" + "\n\n".join(render(it, projects) for it in items)


# ---- upkeep


def register(pid: str, name: str) -> None:
    """Record a project's name on the board, when it is new or changed."""
    board = load_board(max_age=0)
    known = board["projects"].get(pid, {}).get("name")
    if name == known:
        return
    what = f"rename {known} -> {name}" if known else f"register {name}"
    rec = {"kind": "project", "id": pid, "name": name, "created": stamp(now())}
    rec["_mid"] = post(rec, f"project {what}", pid, inbox=False, sender=(pid, name))
    board["records"][rec["_mid"]] = rec
    board["projects"].setdefault(pid, {}).update(name=name, updated=rec["created"])
    _write_json(CACHE / "board.json", board)


def _cleanup(board: dict) -> None:
    """Archive expired items still in the inbox, at most once an hour per machine; no scheduled job needed."""
    stamp_file = CACHE / "cleanup.stamp"
    gone = [it["_mid"] for it in board["items"].values() if not live(it) and not it.get("_archived")]
    if not gone or time.time() - _read_json(stamp_file, 0) < 3600:
        return
    _write_json(stamp_file, time.time())
    try:
        archive(gone)
        for it in board["items"].values():
            if it["_mid"] in gone:
                it["_archived"] = True
                board["records"][it["_mid"]]["_archived"] = True
        _write_json(CACHE / "board.json", board)
    except AnnounceError as e:
        _log(str(e))


# ---- commands


def send(args: argparse.Namespace) -> None:
    board = load_board(max_age=0)
    if args.from_:
        pid = resolve(args.from_, board["projects"])
        my_name = name_of(pid, board["projects"])
    else:
        pid, my_name = identity()
    if not pid:
        raise AnnounceError("[announce] can't tell which project this is: set PLS_PROJECT or pass --from")
    to = sorted({resolve(t, board["projects"]) for t in args.to})
    if not args.text.strip():
        raise AnnounceError("[announce] the text is empty")
    expires = parse_duration(args.expires)
    if not dt.timedelta(0) < expires <= MAX_EXPIRES:
        raise AnnounceError(f"[announce] --expires is at most {MAX_EXPIRES.days}d")
    urgent = args.urgent
    if urgent and len((args.why or "").strip()) < MIN_WHY:
        raise AnnounceError(
            f"[announce] --urgent needs --why: one line ({MIN_WHY}+ characters) naming what breaks or is "
            "wasted if the receiver keeps working before reading this"
        )
    if args.why and not urgent:
        raise AnnounceError("[announce] --why goes with --urgent (a normal announcement needs none)")
    created = now()
    recent = stamp(created - dt.timedelta(minutes=10))
    for it in board["items"].values():
        if it["created"] > recent and (it["from"], it["to"], it["text"]) == (pid, to, args.text.strip()):
            print(f"[announce] already sent as {it['id']} at {it['created']}; not sent again")
            return
    item = {
        "kind": "item",
        "id": secrets.token_hex(3),
        "from": pid,
        "to": to,
        "urgent": urgent,
        "why": (args.why or "").strip() or None,
        "created": stamp(created),
        "expires": stamp(created + expires),
        "text": args.text.strip(),
    }
    who = ", ".join(name_of(t, board["projects"]) for t in to)
    tag = "[urgent] " if urgent else ""
    sender = my_name or name_of(pid, board["projects"])
    first = item["text"].splitlines()[0][:72]
    body = item["text"] + (f"\n\nWhy urgent: {item['why']}" if urgent else "")
    item["_mid"] = post(
        item,
        f"{tag}{sender} -> {who}: {first}",
        body + f"\n\nid {item['id']}, expires {item['expires']}",
        thread=getattr(args, "mail_thread", None),
        sender=(pid, sender),
        to=tuple((t, name_of(t, board["projects"])) for t in to),
    )
    board["records"][item["_mid"]] = item  # so a retry here sees it before Gmail's search does
    board["items"][item["id"]] = item
    _write_json(CACHE / "board.json", board)
    print(f"[announce] sent {item['id']} to {who}")
    for t in (t for t in to if t != ALL and not mailbox_live(board, t)):
        print(
            f"[announce] {name_of(t, board['projects'])} has no live Mailbox thread: it gets this once one is armed again"
        )


def ack(args: argparse.Namespace) -> None:
    pid, my_name = identity(getattr(args, "project", None))
    if not pid:
        raise AnnounceError("[announce] can't tell which project this is: set PLS_PROJECT")
    board = load_board(max_age=0)
    item = board["items"].get(args.id)
    if item is None or not live(item):
        raise AnnounceError(f"[announce] no live announcement {args.id}")
    me = my_name or name_of(pid, board["projects"])
    if acked(board, args.id, pid):
        print(f"[announce] {args.id} is already acked by {me}")
        return
    record = {"kind": "ack", "item": args.id, "by": pid, "created": stamp(now())}
    record["_mid"] = post(
        record,
        f"ack {args.id} by {me}",
        f"{me} acknowledged {args.id}.",
        thread=item.get("_thread"),
        sender=(pid, me),
        to=((item["from"], name_of(item["from"], board["projects"])),),
    )
    board["records"][record["_mid"]] = record  # so this machine sees the ack before Gmail's search does
    board.update(build(board["records"].values()))
    _write_json(CACHE / "board.json", board)
    print(f"[announce] acked {args.id}")


def reply(args: argparse.Namespace) -> None:
    """Answer an item and ack it: the answer goes to its project, in the item's mail thread."""
    board = load_board(max_age=0)
    item = board["items"].get(args.id)
    if item is None:
        raise AnnounceError(f"[announce] no announcement {args.id}")
    args.to, args.mail_thread, args.from_ = [item["from"]], item.get("_thread"), args.project
    send(args)
    pid, _ = identity(args.project)
    if pid in item["to"] and live(item) and not acked(board, args.id, pid):
        ack(argparse.Namespace(id=args.id, project=args.project))  # an answer means the project has acted on it


def show(args: argparse.Namespace) -> None:
    pid, _ = identity()
    board = load_board(max_age=0)
    items = sorted(board["items"].values(), key=lambda it: it["created"]) if args.all else for_project(board, pid)
    if not items:
        print("[announce] no live announcements" + ("" if args.all else " for this project"))
    for it in items if args.all else [it for it in items if live(it)]:
        to = ", ".join(name_of(t, board["projects"]) for t in it["to"])
        done = " (acked)" if pid and acked(board, it["id"], pid) else ""
        print(f"{it['created']} to {to}{done}\n{render(it, board['projects'])}\n")


def _unacked(board: dict, pid: str) -> list[dict]:
    return [it for it in for_project(board, pid) if not acked(board, it["id"], pid)]


def _print_inbox(items: list[dict], board: dict, pid: str) -> None:
    print(deliver(items, board["projects"]))
    print(f"\nOnce your project has acted on or passed on an item: pls-announce ack <id> --project {pid}")


def _my_project(args: argparse.Namespace) -> str:
    pid, _ = identity(args.project)
    if not pid:
        raise AnnounceError("[announce] can't tell which project this is: pass --project or set PLS_PROJECT")
    return pid


def inbox(args: argparse.Namespace) -> None:
    """Print the live items to the caller's project that it hasn't acked; silent when there are none."""
    pid = _my_project(args)
    board = load_board()
    if items := _unacked(board, pid):
        _print_inbox(items, board, pid)


def mailbox_live(board: dict, pid: str) -> bool:
    """Whether the project's Mailbox thread has armed `watch` recently (it re-arms at least every MAILBOX_BEAT)."""
    alive = board["projects"].get(pid, {}).get("alive")
    return bool(alive) and now() - parse_stamp(alive) < MAILBOX_BEAT + dt.timedelta(minutes=20)


def _beat(board: dict, pid: str) -> None:
    """Stamp the board: this project's mailbox is armed."""
    name = name_of(pid, board["projects"])
    rec = {"kind": "alive", "id": pid, "created": stamp(now())}
    try:
        rec["_mid"] = post(rec, f"mailbox {name} armed", f"{name}'s mailbox is armed.", inbox=False, sender=(pid, name))
    except AnnounceError as e:
        print(e, file=sys.stderr, flush=True)
        return
    board["records"][rec["_mid"]] = rec
    board.setdefault("projects", {}).setdefault(pid, {})["alive"] = rec["created"]
    _write_json(CACHE / "board.json", board)


def watch(args: argparse.Namespace) -> None:
    """Block until the caller's project has an unacked item, then print its inbox and exit 0.

    A session runs it as a background command, so the command's exit wakes the idle session; it exits 3 after
    --timeout so the caller re-arms it before its tool's own limit kills it.
    """
    pid = _my_project(args)
    timeout = parse_duration(args.timeout)
    if timeout > MAILBOX_BEAT:
        raise AnnounceError(f"[announce] --timeout is at most {_fmt(MAILBOX_BEAT)}, so the heartbeat stays fresh")
    end = time.time() + timeout.total_seconds()
    if args.name:
        try:
            register(pid, args.name)
        except AnnounceError as e:  # a name can wait for the next arm; the mailbox can't
            print(e, file=sys.stderr, flush=True)
    board = load_board(max_age=0)
    _beat(board, pid)
    _cleanup(board)
    while True:
        try:
            board = load_board(max_age=0)
        except AnnounceError as e:
            if REAUTH in str(e):
                raise  # polling can't recover a refused sign-in; the Mailbox reports it instead
            print(e, file=sys.stderr, flush=True)
        else:
            if items := _unacked(board, pid):
                _print_inbox(items, board, pid)
                return
        if time.time() >= end:
            print(f"[announce] no mail for {args.timeout}; run watch again")
            sys.exit(3)
        time.sleep(args.interval)


def log(args: argparse.Namespace) -> None:
    board = load_board(max_age=0)
    recs = sorted((r for r in board["records"].values() if r), key=lambda r: r.get("created", ""), reverse=True)
    shown = 0
    for r in recs:
        subject = r.get("_subject", "").removeprefix(SUBJECT_TAG).strip()
        if args.urgent and not subject.startswith(("[urgent]", "[blocking]")):
            continue
        if args.project and norm(args.project) not in norm(subject):
            continue
        print(f"{r.get('created', '?')}  {subject}")
        if (shown := shown + 1) >= args.n:
            break
    print(f"\nboard: {BOARD_URL}")


def projects(args: argparse.Namespace) -> None:
    board = load_board(max_age=0)
    for pid, p in sorted(board["projects"].items(), key=lambda kv: kv[1].get("name", "").lower()):
        box = "mailbox live" if mailbox_live(board, pid) else f"mailbox down (last armed {p.get('alive', 'never')})"
        print(f"{p.get('name', '?'):<32} {pid}  {box}")


def auth(args: argparse.Namespace) -> None:
    """Sign in to the board's Gmail account on a machine with a browser; saves the refresh token.

    The client id and secret default to the saved credentials, so a re-sign-in needs no arguments.
    """
    try:
        saved = credentials()
    except AnnounceError:
        saved = {}
    args.client_id = args.client_id or saved.get("client_id")
    args.client_secret = args.client_secret or saved.get("client_secret")
    if not (args.client_id and args.client_secret):
        raise AnnounceError("[announce] no saved client: pass --client-id and --client-secret the first time")
    state = secrets.token_urlsafe(16)
    got: dict[str, str] = {}

    class Catch(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # the stdlib's handler name
            query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
            got.update(query)
            self.send_response(200)
            self.end_headers()
            done = "code" in query or "error" in query  # an unquoted curl drops everything after the first &
            self.wfile.write(b"pls announce: got it." if done else b"pls announce: no code in this address; quote it.")

        def log_message(self, *a: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Catch)
    redirect = f"http://127.0.0.1:{server.server_port}"
    url = (
        AUTH_URL
        + "?"
        + urllib.parse.urlencode({
            "client_id": args.client_id,
            "redirect_uri": redirect,
            "response_type": "code",
            "scope": SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        })
    )
    print(f"[announce] sign in as the board's Gmail account:\n{url}")
    if os.environ.get("DISPLAY") or sys.platform == "darwin":
        webbrowser.open(url)  # over SSH a console browser would take the terminal, so only with a screen

    def serve() -> None:
        while "code" not in got and "error" not in got:
            server.handle_request()

    threading.Thread(target=serve, daemon=True).start()
    print("[announce] if the browser can't reach this machine (SSH), paste the 127.0.0.1 address it ends on here:")
    while "code" not in got and "error" not in got:
        ready, _, _ = select.select([sys.stdin], [], [], 0.5)
        if ready and (line := sys.stdin.readline().strip()):
            got.update(dict(urllib.parse.parse_qsl(urllib.parse.urlparse(line).query)))
    if got.get("state") != state or "code" not in got:
        raise AnnounceError(f"[announce] sign-in failed: {got.get('error', 'state mismatch')}")
    form = {
        "code": got["code"],
        "client_id": args.client_id,
        "client_secret": args.client_secret,
        "redirect_uri": redirect,
        "grant_type": "authorization_code",
    }
    r = _http(TOKEN_URL, "POST", form=form)
    if "refresh_token" not in r:
        raise AnnounceError("[announce] Google returned no refresh token; remove the app's access and sign in again")
    creds = {"client_id": args.client_id, "client_secret": args.client_secret, "refresh_token": r["refresh_token"]}
    _write_json(CRED_FILE, creds, mode=0o600)
    (CACHE / "token.json").unlink(missing_ok=True)  # the old token's access token must not outlive it
    print(f"[announce] saved {CRED_FILE}. For cloud threads, add these three secrets to the cloud environment:")
    for k, v in zip(CRED_ENV, creds.values(), strict=True):
        print(f"  {k}={v}")


def _fmt(t: dt.timedelta) -> str:
    return f"{int(t.total_seconds() // 3600)}h"


USAGE = """usage: pls announce --to PROJECT [--to ...] [--urgent --why WHY] [--expires 1d] TEXT
       pls announce reply ID [--urgent --why WHY] [--project P] TEXT   answer an item (and ack it)
       pls announce ack ID [--project P]  acknowledge an announcement for your project
       pls announce inbox [--project P]   items to your project it hasn't acked
       pls announce watch [--project P] [--name NAME] [--timeout 110m]  wait for one; a Mailbox thread runs it
       pls announce list [--all]      live announcements for your project (--all: every project's, expired too)
       pls announce log [-n N] [--project NAME] [--urgent]   every send and ack, newest first
       pls announce projects          known project names and ids
       pls announce auth [--client-id ID --client-secret S]   Gmail sign-in (a machine with a browser)

Each project's Mailbox thread runs `watch` in the background and posts every item sent to the project in its
thread, where the coordinator acts on it or passes it on. `--name` registers the project's name on the board.

Urgent means: if the receiver keeps working before reading it, something breaks or is wasted (data a run reads is
changing, a shared resource goes down, a merge breaks a command they use now). Everything else is normal."""


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pls announce", usage=USAGE, add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--to", action="append", default=[])
    p.add_argument("--urgent", action="store_true")
    p.add_argument("--why")
    p.add_argument("--expires", default=f"{DEFAULT_EXPIRES.days}d")
    p.add_argument("--from", dest="from_")
    p.add_argument("text", nargs="?")
    return p


def _subparser(verb: str) -> argparse.ArgumentParser:
    sp = argparse.ArgumentParser(prog=f"pls announce {verb}")
    if verb == "ack":
        sp.add_argument("id")
        sp.add_argument("--project")
    elif verb == "inbox":
        sp.add_argument("--project")
    elif verb == "watch":
        sp.add_argument("--project")
        sp.add_argument("--name")
        sp.add_argument("--interval", type=float, default=15.0)
        sp.add_argument("--timeout", default=f"{int(MAILBOX_BEAT.total_seconds() // 60)}m")
    elif verb == "list":
        sp.add_argument("--all", action="store_true")
    elif verb == "log":
        sp.add_argument("-n", type=int, default=30)
        sp.add_argument("--project")
        sp.add_argument("--urgent", action="store_true")
    elif verb == "reply":
        sp.add_argument("id")
        sp.add_argument("--urgent", action="store_true")
        sp.add_argument("--why")
        sp.add_argument("--expires", default=f"{DEFAULT_EXPIRES.days}d")
        sp.add_argument("--project")
        sp.add_argument("text")
    elif verb == "auth":
        sp.add_argument("--client-id")
        sp.add_argument("--client-secret")
    return sp


SUBCOMMANDS = {
    "reply": reply,
    "ack": ack,
    "inbox": inbox,
    "watch": watch,
    "list": show,
    "log": log,
    "projects": projects,
    "auth": auth,
}


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["hook"]:
        return  # Claude Code settings that still run the removed delivery hook stay silent
    try:
        if argv[:1] and argv[0] in SUBCOMMANDS:
            SUBCOMMANDS[argv[0]](_subparser(argv[0]).parse_args(argv[1:]))
            return
        args = parser().parse_args(argv)
        if args.help or not argv:
            print(USAGE)
            return
        if not args.to or not args.text:
            raise AnnounceError("[announce] a send needs --to and the text\n\n" + USAGE)
        send(args)
    except AnnounceError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
