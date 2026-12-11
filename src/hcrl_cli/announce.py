"""`pls announce`: announcements between claude.ai projects, delivered into their threads by a Claude Code hook.

Each announcement is a JSON file on the data-only `announcements` branch of a private repo, written through the
GitHub API with `gh`. Standard library only, so cloud threads send and receive without the ilab venv
(`python3 -m hcrl_cli.announce` with `src/` on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import difflib
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = "hcrl-isaac/hcrl_isaaclab"
BRANCH = "announcements"
BOARD_URL = f"https://github.com/{REPO}/commits/{BRANCH}"
CACHE = Path(os.environ.get("PLS_ANNOUNCE_CACHE", Path.home() / ".cache" / "pls-announce"))
REFRESH_S = 60  # a thread's hook reaches GitHub at most once a minute
GH_TIMEOUT_S = 8
DEFAULT_EXPIRES, MAX_EXPIRES = dt.timedelta(days=1), dt.timedelta(days=14)
MAX_BLOCK = dt.timedelta(hours=1)
MIN_WHY = 20  # characters: a --why must name what breaks or is wasted
ALL = "all"
PROJECT_ID = re.compile(r"\bchan_[A-Za-z0-9]{10,}\b")
# a wake's own tag carries the project's current name; the session-context line is fixed at thread start
WAKE_TAG = re.compile(r'<project id="(chan_[A-Za-z0-9]+)"(?: name="([^"]*)")?')
CONTEXT_LINE = re.compile(r'Project: "([^"]*)" \(id: `?(chan_[A-Za-z0-9]+)`?\)')
DURATION = re.compile(r"^(\d+)([mhd])$")
UNITS = {"m": "minutes", "h": "hours", "d": "days"}


class AnnounceError(Exception):
    """A refusal shown to the caller as is."""


# ---- time and names


def now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def stamp(t: dt.datetime) -> str:
    return t.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_stamp(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC)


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
    """A `--to` value (a project name as the app shows it, a project id, or `all`) -> a project id or `all`."""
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


# ---- GitHub through gh


def gh(path: str, method: str = "GET", body: dict | None = None) -> dict | list:
    """One `gh api` call; raises AnnounceError with gh's message on failure."""
    cmd = ["gh", "api", "-X", method, path, "-H", "Accept: application/vnd.github+json"]
    if body is not None:
        cmd += ["--input", "-"]
    try:
        r = subprocess.run(
            cmd,
            input=json.dumps(body) if body is not None else None,
            capture_output=True,
            text=True,
            timeout=GH_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise AnnounceError(f"[announce] gh api {path}: {e}") from e
    if r.returncode != 0:
        raise AnnounceError(f"[announce] gh api {method} {path}: {(r.stderr or r.stdout).strip()}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def head_sha() -> str:
    return gh(f"repos/{REPO}/git/ref/heads/{BRANCH}")["object"]["sha"]


def read_blob(sha: str) -> str:
    return base64.b64decode(gh(f"repos/{REPO}/git/blobs/{sha}")["content"]).decode()


def commit(changes: dict[str, str | None], message: str, tries: int = 4) -> str:
    """Write `changes` (path -> text, or None to delete) as one commit on the branch; retries a lost race."""
    for attempt in range(tries):
        parent = head_sha()
        base_tree = gh(f"repos/{REPO}/git/commits/{parent}")["tree"]["sha"]
        entries = [
            {"path": p, "mode": "100644", "type": "blob", **({"content": c} if c is not None else {"sha": None})}
            for p, c in changes.items()
        ]
        tree = gh(f"repos/{REPO}/git/trees", "POST", {"base_tree": base_tree, "tree": entries})["sha"]
        new = gh(f"repos/{REPO}/git/commits", "POST", {"message": message, "tree": tree, "parents": [parent]})["sha"]
        try:
            gh(f"repos/{REPO}/git/refs/heads/{BRANCH}", "PATCH", {"sha": new, "force": False})
            return new
        except AnnounceError:
            if attempt == tries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))  # another writer moved the branch: rebuild on its head
    raise AssertionError("unreachable")


# ---- the board: the branch's state, cached per machine


def _read_json(path: Path, default: object) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def load_board(max_age: float = REFRESH_S) -> dict:
    """The branch's items, acks and projects, fetched again only when the cache is older than `max_age` seconds."""
    path = CACHE / "board.json"
    board = _read_json(path, {"fetched": 0, "head": "", "items": {}, "acks": [], "projects": {}, "blobs": {}})
    if time.time() - board["fetched"] < max_age:
        return board
    board["fetched"] = time.time()  # a failed fetch also waits out the interval, so an outage costs one try a minute
    _write_json(path, board)
    head = head_sha()
    if head != board["head"]:
        tree = gh(f"repos/{REPO}/git/trees/{head}?recursive=1")["tree"]
        blobs = {e["path"]: e["sha"] for e in tree if e["type"] == "blob"}
        items = {}
        for p, sha in blobs.items():
            if p.startswith("items/") and p.endswith(".json"):  # items never change, so a known blob is reused
                iid = p.removeprefix("items/").removesuffix(".json")
                items[iid] = board["items"][iid] if board["blobs"].get(p) == sha else json.loads(read_blob(sha))
        if blobs.get("projects.json") and blobs["projects.json"] != board["blobs"].get("projects.json"):
            board["projects"] = json.loads(read_blob(blobs["projects.json"]))
        board.update(head=head, items=items, blobs=blobs, acks=[p for p in blobs if p.startswith("acks/")])
    _write_json(path, board)
    return board


def acked(board: dict, iid: str, pid: str) -> bool:
    return f"acks/{iid}/{pid}" in board["acks"]


def live(item: dict, at: dt.datetime | None = None) -> bool:
    return parse_stamp(item["expires"]) > (at or now())


def for_project(board: dict, pid: str | None) -> list[dict]:
    """Live items addressed to `pid` (or to everyone), oldest first, never the project's own."""
    out = [
        it
        for it in board["items"].values()
        if live(it) and it["from"] != pid and (ALL in it["to"] or (pid is not None and pid in it["to"]))
    ]
    return sorted(out, key=lambda it: it["created"])


def expired_changes(board: dict) -> dict[str, None]:
    """Deletions for every expired item and its acks."""
    gone = {iid for iid, it in board["items"].items() if not live(it)}
    paths = [f"items/{iid}.json" for iid in gone] + [a for a in board["acks"] if a.split("/")[1] in gone]
    return dict.fromkeys(paths)


def blocking(board: dict, pid: str | None, verb: str) -> dict | None:
    """The live, unacked item that blocks `pls <verb>` for this project, if any."""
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


def identity() -> tuple[str | None, str | None]:
    """(project id, project name) of the caller: PLS_PROJECT, else what the hook learned for this Claude session."""
    env = os.environ.get("PLS_PROJECT", "").strip()
    if env:
        if PROJECT_ID.fullmatch(env):
            return env, None
        board = _safe_board()
        pid = resolve(env, board["projects"]) if board else None
        return pid, env
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    state = _read_json(session_file(sid), {}) if sid else {}
    return state.get("project"), state.get("name")


def learn_identity(prompt: str) -> tuple[str | None, str | None]:
    """A project id and current name read from a wake's text (name None when the wake carries none)."""
    if m := WAKE_TAG.search(prompt):
        return m.group(1), m.group(2)
    if m := CONTEXT_LINE.search(prompt):
        return m.group(2), None  # a thread-start name may be stale, so it only names a project not yet registered
    return None, None


def context_name(prompt: str) -> str | None:
    m = CONTEXT_LINE.search(prompt)
    return m.group(1) if m else None


def _safe_board(max_age: float = REFRESH_S) -> dict | None:
    try:
        return load_board(max_age)
    except AnnounceError as e:
        _log(str(e))
        return None


def _log(msg: str) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / "hook.log", "a") as f:
            f.write(f"{stamp(now())} {msg}\n")
    except OSError:
        pass


# ---- rendering


def render(it: dict, projects: dict[str, dict], pid: str | None) -> str:
    head = f"[announcement {it['id']} from {name_of(it['from'], projects)}"
    if it.get("urgent"):
        head += f", URGENT: {it['why']}"
    lines = [head + "]", it["text"]]
    if it.get("block_until") and parse_stamp(it["block_until"]) > now():
        verbs = ", ".join(f"pls {v}" for v in it["block"])
        lines.append(f"Blocks {verbs} until {it['block_until']} unless your project acks it.")
    if it.get("urgent") or it.get("block"):
        lines.append(f"Ack once your project has acted on it: pls announce ack {it['id']}")
    return "\n".join(lines)


def deliver(items: list[dict], projects: dict[str, dict], pid: str | None) -> str:
    if not items:
        return ""
    head = (
        f"Cross-project announcement{'s' if len(items) > 1 else ''} (pls announce; shown once per thread). "
        "Act on it if it affects your work, and tell the person if it changes what they asked for."
    )
    return head + "\n\n" + "\n\n".join(render(it, projects, pid) for it in items)


# ---- the hook


def hook(event: dict) -> dict | None:
    """Claude Code hook: learn the thread's project from its wakes, then hand it any announcement it hasn't seen."""
    name = event.get("hook_event_name")
    sid = event.get("session_id") or "unknown"
    sfile = session_file(sid)
    state = _read_json(sfile, {"project": None, "name": None, "seen": []})
    urgent_only = name == "PostToolUse"
    if name == "UserPromptSubmit":
        prompt = event.get("prompt", "")
        pid, current = learn_identity(prompt)
        if pid:
            state["project"] = pid
            state["name"] = current or state.get("name") or context_name(prompt)
            _write_json(sfile, state)
            _register(pid, current, context_name(prompt))
    elif name != "PostToolUse":
        return None
    board = _safe_board()
    if board is None:
        return None
    _cleanup(board)
    fresh = [it for it in for_project(board, state["project"]) if it["id"] not in state["seen"]]
    if urgent_only:
        fresh = [it for it in fresh if it.get("urgent")]
    if not fresh:
        return None
    state["seen"] = [*state["seen"], *(it["id"] for it in fresh)][-500:]
    _write_json(sfile, state)
    text = deliver(fresh, board["projects"], state["project"])
    return {"hookSpecificOutput": {"hookEventName": name, "additionalContext": text}}


def _register(pid: str, current: str | None, start_name: str | None) -> None:
    """Record a project's name in projects.json: a wake's current name always, a thread-start name only if new."""
    board = _safe_board()
    if board is None:
        return
    known = board["projects"].get(pid, {}).get("name")
    name = current if current else (None if known else start_name)
    if not name or name == known:
        return
    projects = {**board["projects"], pid: {"name": name, "updated": stamp(now())}}
    what = f"rename {known} -> {name}" if known else f"register {name}"
    try:
        commit({"projects.json": json.dumps(projects, indent=1, sort_keys=True) + "\n"}, f"{what} ({pid})")
        load_board(max_age=0)
    except AnnounceError as e:
        _log(str(e))


def _cleanup(board: dict) -> None:
    """Delete expired items, at most once an hour per machine, so cleanup needs no scheduled job."""
    stamp_file = CACHE / "cleanup.stamp"
    gone = expired_changes(board)
    if not gone or time.time() - _read_json(stamp_file, 0) < 3600:
        return
    _write_json(stamp_file, time.time())
    try:
        n = sum(p.startswith("items/") for p in gone)
        commit(gone, f"cleanup: {n} expired announcement{'s' if n != 1 else ''}")
    except AnnounceError as e:
        _log(str(e))


# ---- commands


def send(args: argparse.Namespace) -> None:
    pid, my_name = identity()
    if args.from_:
        pid, my_name = None, args.from_
    board = load_board(max_age=0)
    if args.from_:
        pid = resolve(args.from_, board["projects"])
    if not pid:
        raise AnnounceError(
            "[announce] can't tell which project this is: run it from a project thread, or set PLS_PROJECT or --from"
        )
    to = sorted({resolve(t, board["projects"]) for t in args.to})
    expires = parse_duration(args.expires)
    if expires > MAX_EXPIRES:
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
        if span > MAX_BLOCK:
            raise AnnounceError(f"[announce] --block-for is at most {_fmt(MAX_BLOCK)}")
        block = sorted({v.strip() for v in args.block.split(",") if v.strip()})
        if "announce" in block or not all(re.fullmatch(r"[a-z][a-z0-9-]*", v) for v in block):
            raise AnnounceError("[announce] --block takes pls verbs (e.g. run,stage), never announce")
        block_until = stamp(now() + span)
    elif args.block_for:
        raise AnnounceError("[announce] --block-for goes with --block")
    created = now()
    iid = secrets.token_hex(3)
    item = {
        "id": iid,
        "from": pid,
        "to": to,
        "urgent": urgent,
        "why": (args.why or "").strip() or None,
        "block": block,
        "block_until": block_until,
        "created": stamp(created),
        "expires": stamp(created + expires),
        "text": args.text.strip(),
    }
    first = item["text"].splitlines()[0][:72]
    who = ", ".join(name_of(t, board["projects"]) for t in to)
    tag = "[blocking] " if block else "[urgent] " if urgent else ""
    changes: dict[str, str | None] = {f"items/{iid}.json": json.dumps(item, indent=1) + "\n", **expired_changes(board)}
    commit(changes, f"{tag}{name_of(pid, board['projects']) if my_name is None else my_name} -> {who}: {first}")
    print(f"[announce] sent {iid} to {who}; board: {BOARD_URL}")


def ack(args: argparse.Namespace) -> None:
    pid, my_name = identity()
    board = load_board(max_age=0)
    if not pid:
        raise AnnounceError("[announce] can't tell which project this is: set PLS_PROJECT")
    item = board["items"].get(args.id)
    if item is None:
        raise AnnounceError(f"[announce] no live announcement {args.id}")
    if acked(board, args.id, pid):
        print(f"[announce] {args.id} is already acked by {name_of(pid, board['projects'])}")
        return
    me = my_name or name_of(pid, board["projects"])
    body = json.dumps({"by": me, "at": stamp(now())}) + "\n"
    commit({f"acks/{args.id}/{pid}": body}, f"ack {args.id} by {me}")
    print(f"[announce] acked {args.id}")


def show(args: argparse.Namespace) -> None:
    pid, _ = identity()
    board = load_board(max_age=0)
    items = sorted(board["items"].values(), key=lambda it: it["created"]) if args.all else for_project(board, pid)
    if not items:
        print("[announce] no live announcements" + ("" if args.all else " for this project"))
    for it in items:
        to = ", ".join(name_of(t, board["projects"]) for t in it["to"])
        done = " (acked)" if pid and acked(board, it["id"], pid) else ""
        print(f"{it['created']} to {to}{done}\n{render(it, board['projects'], pid)}\n")


def log(args: argparse.Namespace) -> None:
    commits = gh(f"repos/{REPO}/commits?sha={BRANCH}&per_page={args.n}")
    for c in commits:
        msg = c["commit"]["message"].splitlines()[0]
        if args.urgent and not msg.startswith(("[urgent]", "[blocking]")):
            continue
        if args.project and norm(args.project) not in norm(msg):
            continue
        print(f"{c['commit']['committer']['date']}  {msg}")
    print(f"\nboard: {BOARD_URL}")


def projects(args: argparse.Namespace) -> None:
    board = load_board(max_age=0)
    for pid, p in sorted(board["projects"].items(), key=lambda kv: kv[1].get("name", "").lower()):
        print(f"{p.get('name', '?'):<32} {pid}")


def install_hook(args: argparse.Namespace) -> None:
    """Add the delivery hook to a Claude Code settings file (idempotent)."""
    src = Path(__file__).resolve().parents[1]
    cmd = f"PYTHONPATH={shlex.quote(str(src))} python3 -m hcrl_cli.announce hook"
    path = Path(args.settings).expanduser()
    settings = _read_json(path, {}) if path.exists() else {}
    hooks = settings.setdefault("hooks", {})
    for event in ("UserPromptSubmit", "PostToolUse"):
        groups = [
            g
            for g in hooks.get(event, [])
            if not any("hcrl_cli.announce hook" in h.get("command", "") for h in g.get("hooks", []))
        ]
        groups.append({"hooks": [{"type": "command", "command": cmd, "timeout": 20}]})
        hooks[event] = groups
    _write_json(path, settings)
    print(f"[announce] delivery hook installed in {path}")


def check_verb(verb: str) -> str | None:
    """The refusal for `pls <verb>` while an announcement blocks it for this project, else None."""
    try:
        pid, _ = identity()
    except AnnounceError:
        return None
    if pid is None:
        return None
    board = _safe_board()
    it = blocking(board, pid, verb) if board else None
    if it is None:
        return None
    return f"[pls] pls {verb} is blocked by an announcement until {it['block_until']}:\n\n" + render(
        it, board["projects"], pid
    )


def _fmt(t: dt.timedelta) -> str:
    return f"{int(t.total_seconds() // 3600)}h"


USAGE = """usage: pls announce --to PROJECT [--to ...] [--urgent --why WHY] [--block VERBS --block-for 1h] [--expires 1d] TEXT
       pls announce ack ID            acknowledge an announcement for your project (lifts any block on it)
       pls announce list [--all]      live announcements for your project (--all: every project's)
       pls announce log [-n N] [--project NAME] [--urgent]   the board: every send and ack, newest first
       pls announce projects          known project names and ids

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
    sub = {"ack": ack, "list": show, "log": log, "projects": projects, "install-hook": install_hook}
    try:
        if argv[:1] and argv[0] in sub:
            sp = argparse.ArgumentParser(prog=f"pls announce {argv[0]}")
            if argv[0] == "ack":
                sp.add_argument("id")
            elif argv[0] == "list":
                sp.add_argument("--all", action="store_true")
            elif argv[0] == "log":
                sp.add_argument("-n", type=int, default=30)
                sp.add_argument("--project")
                sp.add_argument("--urgent", action="store_true")
            elif argv[0] == "install-hook":
                sp.add_argument("--settings", default="~/.claude/settings.json")
            sub[argv[0]](sp.parse_args(argv[1:]))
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
