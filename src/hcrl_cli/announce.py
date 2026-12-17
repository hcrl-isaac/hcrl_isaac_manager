"""`pls announce`: announcements between claude.ai projects, delivered into their threads by a Claude Code hook.

Announcements, acks and project names are emails in a dedicated Gmail inbox, sent and read through the Gmail API
(reachable from cloud threads, unlike mail ports), so the inbox is also the readable board. Standard library only:
cloud threads run it without the ilab venv (`python3 -m hcrl_cli.announce` with `src/` on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import difflib
import fcntl
import http.server
import json
import os
import re
import secrets
import shlex
import sys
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
FETCH_CAP = 25  # uncached mails read per refresh, so a cold cache fills over a few calls within the hook timeout
SUBJECT_TAG = "[pls]"
REFRESH_S = 60  # a thread's hook reaches Gmail at most once a minute
HTTP_TIMEOUT_S = 8
DEFAULT_EXPIRES, MAX_EXPIRES = dt.timedelta(days=1), dt.timedelta(days=14)
MAX_BLOCK = dt.timedelta(hours=1)
MAILBOX_BEAT = dt.timedelta(minutes=110)  # a mailbox re-arms `watch` within this, under the 2 h background-task cap
MIN_WHY = 20  # characters: a --why must name what breaks or is wasted
ALL = "all"
PROJECT_ID = re.compile(r"\bchan_[A-Za-z0-9]{10,}\b")
# a wake's own tag carries the project's current name; the session-context line is fixed at thread start
WAKE_TAG = re.compile(r'<project id="(chan_[A-Za-z0-9]+)"(?: name="([^"]*)")?')
CONTEXT_LINE = re.compile(r'Project: "([^"]*)" \(id: `?(chan_[A-Za-z0-9]+)`?\)')
WAKE_REASON = re.compile(r'<wake reason="([a-z-]+)"')
THREAD_TAG = re.compile(r'<thread ts="(cmsg_[A-Za-z0-9]+)"')
CHAT_MESSAGE = re.compile(r"<project [^>]*>\s*<message ")  # a message right under the project: the project chat
COORDINATOR_REASONS = {"thread-activity", "project-activity", "thread-session-requires-action"}
ENV_LINE = re.compile(r"\bPLS_PROJECT=(chan_[A-Za-z0-9]+)")  # a Remote Control session's instructions name it this way
Party = tuple[str, str]  # (project id, name)
DURATION = re.compile(r"^(\d+)([mhd])$")
UNITS = {"m": "minutes", "h": "hours", "d": "days"}
UTC = dt.timezone(dt.timedelta(0))  # not dt.UTC: the hook runs on hcrl2's system Python 3.10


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
        with open(CACHE / "hook.log", "a") as f:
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
    r = _http(TOKEN_URL, "POST", form=form)
    _write_json(path, {"token": r["access_token"], "expires": time.time() + r.get("expires_in", 3600)}, mode=0o600)
    return r["access_token"]


def gmail(path: str, method: str = "GET", body: dict | None = None, **params: Any) -> dict:
    query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
    return _http(f"{GMAIL}/{path}{query}", method, body=body, token=access_token())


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


def for_session(board: dict, state: dict) -> list[dict]:
    """The items a Claude session gets: a coordinator every item to its project, a thread only urgent ones and
    replies to its own sends.

    Args:
        board: As load_board returns it.
        state: The session's learned project, role and thread.

    Returns:
        The items, oldest first.
    """
    items = for_project(board, state.get("project"))
    if state.get("role") == "coordinator":
        return items
    mine = state.get("thread")
    return [it for it in items if it.get("urgent") or (mine and it.get("thread") == mine)]


def blocking(board: dict, pid: str | None, verb: str) -> dict | None:
    """The live, unacked item that blocks `pls <verb>` for a project.

    Args:
        board: As load_board returns it.
        pid: The caller's project id.
        verb: The pls verb about to run.

    Returns:
        The blocking item, or None.
    """
    if verb == "announce":
        return None  # announce and its ack are never blocked, so a project can always ack its way out
    for it in for_project(board, pid):
        until = it.get("block_until")
        if until and verb in it.get("block", []) and parse_stamp(until) > now() and not acked(board, it["id"], pid):
            return it
    return None


# ---- who this thread is


def session_file(sid: str) -> Path:
    return CACHE / "sessions" / f"{re.sub(r'[^A-Za-z0-9_-]', '_', sid)}.json"


def my_thread() -> str | None:
    """The caller's thread root id, when the hook learned it is a thread (replies to its sends come back there)."""
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    state = _read_json(session_file(sid), {}) if sid else {}
    return state.get("thread") if state.get("role") == "thread" else None


def identity(project: str | None = None) -> tuple[str | None, str | None]:
    """The caller's project.

    Args:
        project: A `--project` id or name, which wins over PLS_PROJECT (coordinators have no hook-learned project).

    Returns:
        (project id, name) from `project` or PLS_PROJECT, else from what the hook learned for this session; else Nones.
    """
    env = (project or os.environ.get("PLS_PROJECT", "")).strip()
    if env:
        if PROJECT_ID.fullmatch(env):
            return env, None
        board = _safe_board()
        return (resolve(env, board["projects"]) if board else None), env
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    state = _read_json(session_file(sid), {}) if sid else {}
    return state.get("project"), state.get("name")


def learn_identity(prompt: str) -> tuple[str | None, str | None]:
    """A project id and current name read from a wake's text (name None when the wake carries none)."""
    if m := WAKE_TAG.search(prompt):
        return m.group(1), m.group(2)
    if m := CONTEXT_LINE.search(prompt):
        return m.group(2), None  # a thread-start name may be stale, so it only names a project not yet registered
    if m := ENV_LINE.search(prompt):
        return m.group(1), None
    return None, None


def learn_role(prompt: str) -> tuple[str | None, str | None]:
    """(role, thread) from a wake: `coordinator` for project-chat and thread-activity wakes, `thread` with its root id
    for a wake inside one thread; Nones when the wake doesn't tell."""
    reason = m.group(1) if (m := WAKE_REASON.search(prompt)) else None
    if reason in COORDINATOR_REASONS or CHAT_MESSAGE.search(prompt):
        return "coordinator", None
    if reason and (m := THREAD_TAG.search(prompt)):
        return "thread", m.group(1)
    return None, None


def context_name(prompt: str) -> str | None:
    m = CONTEXT_LINE.search(prompt)
    return m.group(1) if m else None


def _safe_board(max_age: float = REFRESH_S) -> dict | None:
    """The board, or None when it can't be read: delivery and the verb gate never fail what they ride on."""
    try:
        return load_board(max_age)
    except Exception as e:
        _log(f"{type(e).__name__}: {e}")
        return None


# ---- rendering


def render(it: dict, projects: dict[str, dict]) -> str:
    head = f"[announcement {it['id']} from {name_of(it['from'], projects)}"
    if it.get("thread"):
        head += ", a reply to your thread's announcement"
    if it.get("urgent"):
        head += f", URGENT: {it['why']}"
    lines = [head + "]", it["text"]]
    if it.get("block_until") and parse_stamp(it["block_until"]) > now():
        verbs = ", ".join(f"pls {v}" for v in it["block"])
        lines.append(f"Blocks {verbs} until {it['block_until']} unless your project acks it.")
    if it.get("urgent"):
        lines.append(f"Ack once your project has acted on it: pls announce ack {it['id']}")
    if it.get("from_thread"):
        lines.append(
            f'Implementation details go straight to the sending thread: pls announce reply {it["id"]} "<text>"'
        )
    return "\n".join(lines)


def deliver(items: list[dict], projects: dict[str, dict]) -> str:
    if not items:
        return ""
    head = (
        f"Cross-project announcement{'s' if len(items) > 1 else ''} (pls announce; shown once per session). "
        "Act on it if it affects your work, and tell the person if it changes what they asked for. A coordinator "
        "passes an item on to the threads it concerns."
    )
    return head + "\n\n" + "\n\n".join(render(it, projects) for it in items)


# ---- the hook


def hook(event: dict) -> dict | None:
    """Claude Code hook: learn the thread's project from its wakes, then hand it any announcement it hasn't seen."""
    name = event.get("hook_event_name")
    if name not in ("UserPromptSubmit", "PostToolUse"):
        return None
    sfile = session_file(event.get("session_id") or "unknown")
    sfile.parent.mkdir(parents=True, exist_ok=True)
    with open(sfile.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # parallel tool calls run hooks at once: one delivery each
        return _hook(name, sfile, event)


def _hook(name: str, sfile: Path, event: dict) -> dict | None:
    state = _read_json(sfile, {"project": None, "name": None, "seen": []})
    if name == "UserPromptSubmit":
        prompt = event.get("prompt", "")
        pid, current = learn_identity(prompt)
        if pid:
            state.update(project=pid, name=current or state.get("name") or context_name(prompt))
            role, thread = learn_role(prompt)
            if role and not state.get("role"):  # a session's role never changes; its first telling wake decides
                state.update(role=role, thread=thread)
            _write_json(sfile, state)
            _register(pid, current, context_name(prompt))
    board = _safe_board()
    if board is None:
        return None
    _cleanup(board)
    fresh = [it for it in for_session(board, state) if it["id"] not in state["seen"]]
    if name == "PostToolUse":  # mid-turn only urgent items interrupt; the rest wait for the next turn
        fresh = [it for it in fresh if it.get("urgent")]
    if not fresh:
        return None
    state["seen"] = [*state["seen"], *(it["id"] for it in fresh)][-500:]
    _write_json(sfile, state)
    return {"hookSpecificOutput": {"hookEventName": name, "additionalContext": deliver(fresh, board["projects"])}}


def _register(pid: str, current: str | None, start_name: str | None) -> None:
    """Record a project's name: a wake's current name always, a thread-start name only for an unknown project."""
    board = _safe_board()
    if board is None:
        return
    known = board["projects"].get(pid, {}).get("name")
    name = current if current else (None if known else start_name)
    if not name or name == known:
        return
    what = f"rename {known} -> {name}" if known else f"register {name}"
    try:
        rec = {"kind": "project", "id": pid, "name": name, "created": stamp(now())}
        rec["_mid"] = post(rec, f"project {what}", pid, inbox=False, sender=(pid, name))
        board["records"][rec["_mid"]] = rec  # so other threads here don't post it again before search catches up
        board["projects"][pid] = {"name": name, "updated": rec["created"]}
        _write_json(CACHE / "board.json", board)
    except AnnounceError as e:
        _log(str(e))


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
        raise AnnounceError(
            "[announce] can't tell which project this is: run it from a project thread, or set PLS_PROJECT or --from"
        )
    to = sorted({resolve(t, board["projects"]) for t in args.to})
    if not args.text.strip():
        raise AnnounceError("[announce] the text is empty")
    expires = parse_duration(args.expires)
    if not dt.timedelta(0) < expires <= MAX_EXPIRES:
        raise AnnounceError(f"[announce] --expires is at most {MAX_EXPIRES.days}d")
    urgent = args.urgent or bool(args.block)
    if urgent and len((args.why or "").strip()) < MIN_WHY:
        raise AnnounceError(
            f"[announce] --urgent and --block need --why: one line ({MIN_WHY}+ characters) naming what breaks or is "
            "wasted if the receiver keeps working before reading this"
        )
    if args.why and not urgent:
        raise AnnounceError("[announce] --why goes with --urgent (a normal announcement needs none)")
    block, block_until = [], None
    if args.block:
        if not args.block_for:
            raise AnnounceError(
                f"[announce] --block needs --block-for (at most {_fmt(MAX_BLOCK)}), so it can't deadlock"
            )
        span = parse_duration(args.block_for)
        if not dt.timedelta(0) < span <= MAX_BLOCK:
            raise AnnounceError(f"[announce] --block-for is at most {_fmt(MAX_BLOCK)}")
        block = sorted({v.strip() for v in args.block.split(",") if v.strip()})
        verbs = pls_verbs()
        if "announce" in block or not block or (verbs and not set(block) <= verbs):
            raise AnnounceError(f"[announce] --block takes pls verbs (e.g. run,stage), never announce: {sorted(verbs)}")
        block_until = stamp(now() + span)
    elif args.block_for:
        raise AnnounceError("[announce] --block-for goes with --block")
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
        "block": block,
        "block_until": block_until,
        "created": stamp(created),
        "expires": stamp(created + expires),
        "text": args.text.strip(),
        "from_thread": my_thread(),
        "thread": getattr(args, "thread", None),
    }
    who = ", ".join(name_of(t, board["projects"]) for t in to)
    tag = "[blocking] " if block else "[urgent] " if urgent else ""
    sender = my_name or name_of(pid, board["projects"])
    first = item["text"].splitlines()[0][:72]
    body = item["text"] + (f"\n\nWhy urgent: {item['why']}" if urgent else "")
    if block:
        body += f"\nBlocks pls {', '.join(block)} for {who} until {block_until} or their ack."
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
            f"[announce] {name_of(t, board['projects'])} has no live mailbox: it gets this at its coordinator's next turn"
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
    """Answer an item and ack it: the answer goes to its project, delivered to the thread that sent it."""
    board = load_board(max_age=0)
    item = board["items"].get(args.id)
    if item is None:
        raise AnnounceError(f"[announce] no announcement {args.id}")
    args.to, args.thread, args.mail_thread, args.from_ = (
        [item["from"]],
        item.get("from_thread"),
        item.get("_thread"),
        args.project,
    )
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
    print(deliver(items, board["projects"]).replace(" (pls announce; shown once per session)", " (pls announce inbox)"))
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
    """Whether the project's mailbox session has armed `watch` recently (it re-arms at least every MAILBOX_BEAT)."""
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
    _beat(load_board(max_age=0), pid)
    while True:
        try:
            board = load_board(max_age=0)
        except AnnounceError as e:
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


def install_hook(args: argparse.Namespace) -> None:
    """Add the delivery hook to a Claude Code settings file (idempotent)."""
    src = Path(__file__).resolve().parents[1]
    q = shlex.quote(str(src))
    cmd = f"[ ! -d {q} ] || PYTHONPATH={q} python3 -m hcrl_cli.announce hook"  # a missing checkout stays silent
    path = Path(args.settings).expanduser()
    settings = _read_json(path, None) if path.exists() else {}
    if not isinstance(settings, dict):
        raise AnnounceError(f"[announce] {path} doesn't parse as JSON; fix it first (nothing was written)")
    hooks = settings.setdefault("hooks", {})
    for event in ("UserPromptSubmit", "PostToolUse"):
        groups = [
            g
            for g in hooks.get(event, [])
            if not any("hcrl_cli.announce hook" in h.get("command", "") for h in g.get("hooks", []))
        ]
        groups.append({"hooks": [{"type": "command", "command": cmd, "timeout": 30}]})
        hooks[event] = groups
    _write_json(path, settings)
    print(f"[announce] delivery hook installed in {path}")


def auth(args: argparse.Namespace) -> None:
    """One-time sign-in to the board's Gmail account on a machine with a browser; saves the refresh token."""
    state = secrets.token_urlsafe(16)
    got: dict[str, str] = {}

    class Catch(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # the stdlib's handler name
            got.update(dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query)))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"pls announce: signed in, you can close this tab.")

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
    webbrowser.open(url)
    while "code" not in got and "error" not in got:
        server.handle_request()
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
    print(f"[announce] saved {CRED_FILE}. For cloud threads, add these three secrets to the cloud environment:")
    for k, v in zip(CRED_ENV, creds.values(), strict=True):
        print(f"  {k}={v}")


def check_verb(verb: str) -> str | None:
    """The refusal for `pls <verb>` while an announcement blocks it for the caller's project.

    Args:
        verb: The pls verb about to run.

    Returns:
        The refusal text, or None (also whenever the board can't be read).
    """
    try:
        pid, _ = identity()
    except Exception:
        return None
    board = _safe_board() if pid else None
    it = blocking(board, pid, verb) if board else None
    if it is None:
        return None
    return f"[pls] pls {verb} is blocked by an announcement until {it['block_until']}:\n\n" + render(
        it, board["projects"]
    )


def pls_verbs() -> set[str]:
    """pls's verbs, or an empty set where the full CLI doesn't import (a bare cloud checkout)."""
    try:
        from hcrl_cli.cli import VERBS
    except Exception:
        return set()
    return set(VERBS) - {"announce"}


def _fmt(t: dt.timedelta) -> str:
    return f"{int(t.total_seconds() // 3600)}h"


USAGE = """usage: pls announce --to PROJECT [--to ...] [--urgent --why WHY] [--block VERBS --block-for 1h] [--expires 1d] TEXT
       pls announce reply ID [--urgent --why WHY] [--project P] TEXT   answer an item; it reaches the thread that sent it
       pls announce ack ID [--project P]  acknowledge an announcement for your project (lifts any block on it)
       pls announce inbox [--project P]   items to your project it hasn't acked (a coordinator's check each turn)
       pls announce watch [--project P] [--timeout 110m]  wait for one; a mailbox session runs it in the background
       pls announce list [--all]      live announcements for your project (--all: every project's, expired too)
       pls announce log [-n N] [--project NAME] [--urgent]   every send and ack, newest first
       pls announce projects          known project names and ids
       pls announce auth --client-id ID --client-secret S   one-time Gmail sign-in (a machine with a browser)
       pls announce install-hook [--settings PATH]          add the delivery hook to Claude Code's settings

A project's coordinator gets every item sent to the project and passes it on; its threads get only urgent items
(mid-turn) and replies to their own sends.

Urgent means: if the receiver keeps working before reading it, something breaks or is wasted (data a run reads is
changing, a shared resource goes down, a merge breaks a command they use now). Everything else is normal."""


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pls announce", usage=USAGE, add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--to", action="append", default=[])
    p.add_argument("--urgent", action="store_true")
    p.add_argument("--why")
    p.add_argument("--block")
    p.add_argument("--block-for")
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
        sp.set_defaults(block=None, block_for=None)
    elif verb == "install-hook":
        sp.add_argument("--settings", default="~/.claude/settings.json")
    elif verb == "auth":
        sp.add_argument("--client-id", required=True)
        sp.add_argument("--client-secret", required=True)
    return sp


SUBCOMMANDS = {
    "reply": reply,
    "ack": ack,
    "inbox": inbox,
    "watch": watch,
    "list": show,
    "log": log,
    "projects": projects,
    "install-hook": install_hook,
    "auth": auth,
}


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["hook"]:
        try:
            out = hook(json.loads(sys.stdin.read() or "{}"))
        except Exception as e:  # a hook never breaks the thread it runs in
            _log(f"hook: {type(e).__name__}: {e}")
            out = None
        if out:
            print(json.dumps(out))
        return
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
