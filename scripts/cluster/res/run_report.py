"""Run reports: a detached run's watch as its own systemd user service, which messages the project's Runs thread.

A holder with a Runs thread (`pls res reports --holder <h> --to <session>`) gets each watch handed to a service, which
outlives the session that launched the run. A timer restarts a watch that died (a crash, a reboot) and retries unsent
messages, and switches itself off when nothing is watched. Messages hold only the fields run_report.yaml lists.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import leases as ls

if TYPE_CHECKING:
    from evaluate import Stage

INDEX = Path(__file__).with_name("run_report.yaml")
CHECK = "check"  # the holder name whose thread turns the daily check on
SESSION = re.compile(r"session_[A-Za-z0-9]{10,60}")
NAME = re.compile(r"[A-Za-z0-9_-]{4,40}")
TIMER = "hcrl-run-reports"
TICK_MIN = 5
LATE_S = 900.0  # an unsent message this old has failed about three tries
SEND_S = 120
SIGN_IN_S = 3 * 86400.0  # warned of this long before the sign-in ends
RETRY_S = 600.0  # between looks at a run whose log is silent or unreachable
SETTLE_S = 60.0
GIVE_UP_S = 86400.0  # a run silent or unreachable this long is reported once more and dropped
KEEP_SENT = 200
CARRIED = ("PATH", "LARG_USER", "WANDB_BASE_URL", "WANDB_ENTITY")  # never a key or token: rows are plain files
VERDICT = re.compile(r"^\[[^\]]*\] (finished|FAILED|DEAD|BLIND|STALLED)\b")
WORDS = {"finished": "finished", "FAILED": "failed", "DEAD": "silent", "BLIND": "unreachable", "STALLED": "stalled"}
AT_ITER = re.compile(r"\biter (?:stuck at )?(\d+)")


def _home() -> Path:
    return ls.STORE.parent / "reports"


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


@contextmanager
def _lock(name: str) -> Iterator[None]:
    _home().mkdir(parents=True, exist_ok=True)
    with (_home() / f"{name}.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# messages


def build(event: str, **fields: object) -> dict:
    """A message checked against run_report.yaml; an optional field whose value does not fit is left out.

    Raises:
        ValueError: A field the index does not list, or a required one that is missing or does not fit.
    """
    import yaml

    index = yaml.safe_load(INDEX.read_text())
    given = {"type": "run_report", "version": index["version"], "id": uuid.uuid4().hex[:12], "event": event, **fields}
    if unknown := set(given) - set(index["fields"]):
        raise ValueError(f"run_report.yaml lists no field {sorted(unknown)}")
    out = {}
    for name, spec in index["fields"].items():
        value = given.get(name)
        text = "" if value is None else str(value)
        if re.fullmatch(spec["shape"], text, re.ASCII) and len(text) <= spec.get("max_length", 60):
            out[name] = value
        elif spec["required"]:
            raise ValueError(f"run report field {name}={text!r} does not fit {spec['shape']}")
    return out


def _claude() -> str:
    return shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")


def post(session: str, message: dict) -> str:
    """Send one message into a cloud session; "" once accepted, else why not."""
    cmd = [_claude(), "-p", json.dumps(message), "--cloud", session, "--output-format", "json"]
    try:
        out = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SEND_S, cwd=Path.home()
        )
        if out.returncode == 0 and json.loads(out.stdout).get("ok") is True:
            return ""
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired) as e:
        return f"{type(e).__name__}: {e}"[:300]
    return (out.stderr or out.stdout).strip()[-300:] or f"exit {out.returncode}"


def sign_in() -> str:
    """Why messages will soon stop going out ("" while the Claude sign-in is good for ``SIGN_IN_S`` more)."""
    try:
        out = subprocess.run([_claude(), "auth", "status"], capture_output=True, text=True, timeout=SEND_S)
        got = json.loads(out.stdout)
        ends = got.get("loginExpiresAt")
        left = datetime.fromisoformat(ends).timestamp() - time.time() if ends else SIGN_IN_S
    except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired) as e:
        return f"cannot read the Claude sign-in ({type(e).__name__})"
    if not got.get("loggedIn") or left <= 0:
        return "signed out of Claude: `claude auth login`"
    return f"the Claude sign-in ends {ends}: `claude auth login` renews it" if left < SIGN_IN_S else ""


def queue(session: str, message: dict) -> None:
    """Save a message to the outbox, where it stays until a send is accepted."""
    now = time.time()
    _write(_home() / "outbox" / f"{now:017.6f}-{message['id']}.json", {"to": session, "message": message, "at": now})


def outbox() -> list[tuple[Path, dict]]:
    """The unsent messages, oldest first."""
    return [(p, json.loads(p.read_text())) for p in sorted((_home() / "outbox").glob("*.json"))]


def flush() -> int:
    """Send every saved message, keeping each that is not accepted; returns how many stay."""
    left = 0
    with _lock("outbox"):
        for path, row in outbox():
            if why := post(row["to"], row["message"]):
                left += 1
                _write(path, {**row, "tries": row.get("tries", 0) + 1, "why": why})
                print(f"[report] not sent yet ({why}): {json.dumps(row['message'])}", file=sys.stderr)
                continue
            _write(_home() / "sent" / path.name, row)
            path.unlink()
        for old in sorted((_home() / "sent").glob("*.json"))[:-KEEP_SENT]:
            old.unlink()
    return left


# where each holder's reports go


def destinations() -> dict[str, str]:
    """Project (a holder's part before ``/``) -> the cloud session its reports go to."""
    path = _home() / "report_to.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def set_destination(holder: str, session: str) -> None:
    """Send ``holder``'s project's reports to ``session``, or none with ``off``."""
    if session != "off" and not SESSION.fullmatch(session):
        sys.exit(f"[report] {session!r} is not a cloud session id (session_...)")
    with _lock("report_to"):
        table = destinations()
        table.pop(holder.split("/")[0], None)
        if session != "off":
            table[holder.split("/")[0]] = session
        _write(_home() / "report_to.json", table)


# the services


def _unit(name: str) -> str:
    return f"hcrl-run-watch-{name}"


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def _active(unit: str) -> bool:
    return _systemctl("is-active", unit).stdout.strip() in ("active", "activating")


def _row_path(name: str) -> Path:
    return _home() / "watches" / f"{name}.json"


def rows() -> list[dict]:
    """Every run a service watches, oldest first."""
    found = [json.loads(p.read_text()) for p in (_home() / "watches").glob("*.json")]
    return sorted(found, key=lambda r: r["created"])


def _script() -> str:
    """This file in the main checkout, which outlives a worktree, once it has one."""
    import evaluate as ev

    main = Path(ev.local_workspace()) / "scripts" / "cluster" / "res" / Path(__file__).name
    return str(main if main.is_file() else Path(__file__).resolve())


def _start(row: dict) -> str:
    """Start ``row``'s watch service; "" once started, else why not."""
    log = _home() / "logs" / f"{row['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = [f"--setenv={k}={v}" for k, v in row["env"].items()]
    cmd = ["systemd-run", "--user", "--collect", f"--unit={_unit(row['name'])}", *env]
    cmd += ["-p", f"StandardOutput=append:{log}", "-p", f"StandardError=append:{log}"]
    try:
        out = subprocess.run([*cmd, row["python"], row["script"], "watch", row["name"]], capture_output=True, text=True)
    except OSError as e:
        return str(e)
    return "" if out.returncode == 0 else out.stderr.strip() or f"exit {out.returncode}"


def _timer_on(row: dict) -> str:
    """Install and enable the timer that restarts dead watches and retries messages; "" once on, else why not."""
    d = Path.home() / ".config" / "systemd" / "user"
    d.mkdir(parents=True, exist_ok=True)
    env = "".join(f'Environment="{k}={v}"\n' for k, v in row["env"].items())
    run = f"{shlex.quote(row['python'])} {shlex.quote(row['script'])} tick"
    (d / f"{TIMER}.service").write_text(
        f"[Unit]\nDescription=Restart dead run watches and retry unsent run reports\n\n"
        f"[Service]\nType=oneshot\n{env}ExecStart={run}\n"
    )
    (d / f"{TIMER}.timer").write_text(
        f"[Unit]\nDescription=Every {TICK_MIN} min while runs are watched\n\n"
        f"[Timer]\nOnBootSec=2min\nOnActiveSec={TICK_MIN}min\nOnUnitActiveSec={TICK_MIN}min\n\n"
        "[Install]\nWantedBy=timers.target\n"
    )
    _systemctl("daemon-reload")
    out = _systemctl("enable", "--now", f"{TIMER}.timer")
    return "" if out.returncode == 0 else out.stderr.strip() or f"exit {out.returncode}"


def _task(stage: Stage) -> str:
    import move

    argv = json.loads(move.read_stage(stage, "pls_argv.json") or "[]")
    return str(move.launch_value(argv, "--task") or "")


def hand_over(stage: Stage, run: str, target: int, holder: str) -> bool:
    """Give the watch of ``stage``'s run to a service of its own.

    Returns:
        False when ``holder``'s project has no Runs thread or no service could start: the caller watches it then.
    """
    session = destinations().get(holder.split("/")[0]) if holder else None
    name = os.path.basename(stage.dir.rstrip("/"))
    if not session or not NAME.fullmatch(name):
        return False
    try:
        first = build("check-on", stage=name)
    except ImportError as e:  # the service would fail at its first message
        print(f"[report] {sys.executable} cannot write run reports ({e}), so this command watches", file=sys.stderr)
        return False
    with _lock("units"):
        others = rows()
        if any(r["name"] == name for r in others):
            print(f"[report] a service already watches {name}", file=sys.stderr)
            return True
        row = {"name": name, "holder": holder, "to": session, "stage": asdict(stage.t), "dir": stage.dir, "run": run,
               "target": target, "task": _task(stage), "told": [], "trouble": None, "starts": 1,
               "created": time.time(), "python": sys.executable, "script": _script(),
               "env": {k: os.environ[k] for k in CARRIED if os.environ.get(k)}}  # fmt: skip
        _write(_row_path(name), row)
        if why := _timer_on(row) or _start(row):
            _row_path(name).unlink()
            print(f"[report] no service could watch {name}, so this command does: {why}", file=sys.stderr)
            return False
    if not others and (check := destinations().get(CHECK)):
        queue(check, first)
    if flush():
        print("[report] WARNING: a run report could not be sent (above). It is retried every"
              f" {TICK_MIN} min; `pls res reports` shows it", file=sys.stderr)  # fmt: skip
    print(f"[report] service {_unit(name)} watches {name} and reports to {session}", file=sys.stderr)
    return True


def forget(stage_dir: str) -> None:
    """Stop watching a run its holder stopped, with no message."""
    name = os.path.basename(stage_dir.rstrip("/"))
    for row in rows():
        if name in (row["name"], os.path.basename(row["dir"].rstrip("/"))):
            _row_path(row["name"]).unlink(missing_ok=True)
            _systemctl("stop", _unit(row["name"]))


def tick() -> None:
    """The timer's work: restart watches that died, retry unsent messages, and switch off when nothing is left."""
    with _lock("units"):
        for row in rows():
            if _active(_unit(row["name"])):
                continue
            row["starts"] += 1
            _write(_row_path(row["name"]), row)
            why = _start(row)
            print(f"[report] restarted the watch of {row['name']}" + (f": FAILED: {why}" if why else ""), flush=True)
    flush()
    with _lock("units"):
        if not rows() and not outbox():
            _systemctl("disable", "--now", f"{TIMER}.timer")


def status() -> int:
    """Print what is watched and unsent (`pls res reports`); returns 1 when something needs a look."""
    bad = 0
    watched, unsent = rows(), outbox()
    for project, session in destinations().items():
        print(f"{project} reports to {session}")
    for row in watched:
        dead = not _active(_unit(row["name"]))
        bad += dead or bool(row["trouble"])
        state = "NOT RUNNING" if dead else row["trouble"]["event"].upper() if row["trouble"] else "watched"
        print(f"{row['name']}  {state}  {row['task']}  {row['run']}  to {row['target']}  holder {row['holder']}"
              f"  service starts {row['starts']}")  # fmt: skip
    for path, row in unsent:
        age = time.time() - row["at"]
        bad += age > LATE_S
        print(f"UNSENT for {age / 60:.0f} min ({row.get('why', 'not tried')}): {json.dumps(row['message'])}  {path}")
    if (watched or unsent) and not _active(f"{TIMER}.timer"):
        bad += 1
        print(f"TIMER OFF: {TIMER}.timer should run; `systemctl --user enable --now {TIMER}.timer`")
    if (watched or unsent) and (why := sign_in()):
        bad += 1
        print(f"SIGN-IN: {why}")
    print(f"{len(watched)} run(s) watched, {len(unsent)} message(s) unsent, {'PROBLEMS' if bad else 'all well'}")
    return 1 if bad else 0


# one service's watch


class Watch:
    """One service's watch of one run, through its resumes; its row on disk is what a restart continues from."""

    def __init__(self, name: str, sleep: Callable = time.sleep, clock: Callable = time.time) -> None:
        self.row = json.loads(_row_path(name).read_text())
        self.sleep, self.clock = sleep, clock
        self.word, self.iteration = "", None

    def save(self) -> None:
        """Keep the row current, unless `forget` dropped it."""
        if _row_path(self.row["name"]).is_file():
            _write(_row_path(self.row["name"]), self.row)

    def stage(self) -> Stage:
        """The stage of the run as last resumed."""
        import evaluate as ev

        t = {k: tuple(v) if isinstance(v, list) else v for k, v in self.row["stage"].items()}
        stage = ev.Stage(ev.Target(**t))
        stage.dir = self.row["dir"]
        return stage

    def tell(self, event: str, iteration: int | None = None) -> None:
        """Report an event once per stage and iteration, however often the watch restarts."""
        name = os.path.basename(self.row["dir"].rstrip("/"))
        key = f"{event}:{name}:{iteration}"
        if key in self.row["told"]:
            return
        queue(self.row["to"], build(event, stage=name, task=self.row["task"], wandb_run=self.row["run"],
                                    iteration=iteration, target=self.row["target"]))  # fmt: skip
        self.row["told"].append(key)
        self.save()
        flush()

    def launch(self, cmd: list[str], env: dict) -> subprocess.CompletedProcess:
        """Run watch_run.sh, keeping its verdict word and iteration, and report a stall as it is printed."""
        self.word = ""
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True, errors="replace") as p:
            for line in p.stdout:
                print(line, end="", flush=True)
                if at := AT_ITER.search(line):
                    self.iteration = int(at[1])
                    if (t := self.row["trouble"]) and t["iteration"] != self.iteration:  # it trains again
                        self.row["trouble"] = None
                        self.save()
                if m := VERDICT.match(line):
                    self.word = WORDS[m[1]]
                    if self.word == "stalled":
                        self.tell("stalled", self.iteration)
        return subprocess.CompletedProcess(cmd, p.returncode)

    def follow_resumes(self) -> bool:
        """Move on to the stage that continues this run, if any; False when it was continued out of reach."""
        import evaluate as ev
        import resume

        while new := resume._resumed_as(self.row["dir"]):
            if not new.startswith("/"):  # resumed by hand
                return False
            try:
                stage = ev.Stage(ev.make_target(*resume._card(new, self.row["holder"])))
            except SystemExit as e:
                print(f"[report] cannot follow the resumed run {new}: {e}", flush=True)
                return False
            stage.dir = new
            self.move_to(stage)
        return True

    def move_to(self, stage: Stage) -> None:
        """Watch ``stage``, which continues the run, from now on."""
        self.row.update(stage=asdict(stage.t), dir=stage.dir, trouble=None)
        self.save()

    def lost(self, event: str) -> bool:
        """Report a silent or unreachable run once; True once it has been so for ``GIVE_UP_S``."""
        now, t = self.clock(), self.row["trouble"]
        if t is None or t["iteration"] != self.iteration:
            t = {"since": now, "iteration": self.iteration}
        self.row["trouble"] = {**t, "event": event}
        self.save()
        self.tell(event, self.iteration)
        if now - t["since"] < GIVE_UP_S:
            return False
        self.tell("gave-up", self.iteration)
        return True

    def step(self) -> bool:
        """Watch the run to its next end; True once nothing is left to watch."""
        import follow
        import move
        import resume

        if not self.follow_resumes():
            return True
        stage = self.stage()
        rc = 1
        if (got := follow.started(stage)) is not None:
            self.row["run"], self.row["target"] = got
            self.save()
            rc = follow._watch_once(stage, *got, self.row["name"], self.launch)
        else:
            self.word = "failed" if follow._probe(stage, "echo up").strip() == "up" else "unreachable"
        if rc == 0:
            self.tell("finished", self.iteration)
            return True
        if stage.t.kind == "slurm":
            cut: list[int] = []

            def on_cut(ckpt: int) -> None:
                cut.append(ckpt)
                self.tell("cut", ckpt)

            new = resume.after_cut(stage, self.row["holder"], self.row["name"], on_cut)
            if new is not None:
                self.move_to(new)
                if got := follow.started(new):
                    self.row["run"], self.row["target"] = got
                self.tell("resumed", cut[0] if cut else None)
                return False
            if resume._resumed_as(stage.dir):  # by another watch, or by hand
                return False
            if cut:
                self.tell("not-resumed", cut[0])
                return True
            hold = resume.hold_end(stage.t)["state"]
            if hold and hold not in resume.SLURM_LIVE and self.word in ("silent", "unreachable"):
                self.word = "failed"  # its node is gone, so its log stays as it is
        if self.word in ("silent", "unreachable"):
            if self.lost(self.word):
                return True
            self.sleep(RETRY_S)
            return False
        self.sleep(SETTLE_S)  # `pls run --stop` ends this service once the run it kills is gone
        if move.read_stage(stage, "stop") is None:
            self.tell("failed", self.iteration)
        return True

    def run(self) -> None:
        """Watch to the end, then drop the row."""
        while not self.step():
            pass
        _row_path(self.row["name"]).unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1] == "tick":
        tick()
    else:
        Watch(sys.argv[2]).run()
