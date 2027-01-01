"""Before a Ray submit: upload the changed artifacts the job uses, then check that W&B holds what it needs.

The check fails if an entry the job needs has no artifact at its path, or (from a worktree set) holds other data than
that artifact, which the job would silently train on instead.

Ray jobs exclude every exported policy (``policies/<task>/<robot>/<name>``, a dir or a file) and every ``style_data``
dir from their upload (scripts/ray/tools/*.template.yaml) and fetch them as artifacts by rel_path. A train or bench
job needs what its cfgs (job_cfg.py) reference; any other job, or one whose cfgs cannot be built, needs all.

Usage:
    python scripts/ray/preflight.py <ray_interface.sh command> <its arguments>
"""

from __future__ import annotations

import base64
import functools
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from types import ModuleType
from typing import Any

MANAGER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# per-user state (resources/, workspace.yaml): the main checkout's when run from a manager worktree
WORKSPACE_DIR = os.environ.get("WORKSPACE_DIR") or MANAGER_DIR
RESOURCES = os.path.join(WORKSPACE_DIR, "resources")
SKIP_DIRS = {".git", "worktrees", "logs", "outputs", "wandb", "__pycache__", ".claude"}
# the excludes every job template must carry for artifact_only_dirs() to describe what the job leaves out
ARTIFACT_EXCLUDES = ("**/policies/*/*/*", "**/style_data/**")
# other excludes every job template must carry: gitignored session docs, and git state (which collides on the worker)
UPLOAD_EXCLUDES = ("**/.claude/**", "**/.git")

# the ray_interface.sh commands whose scripts build their cfgs as job_cfg.py does; a `run` script may replay a run's
# dumped cfgs or edit its own
CFG_COMMANDS = ("job", "job_distributed", "bench")
CFG_TIMEOUT_S = 300  # a cfg build takes well under a minute

sys.path.insert(0, os.path.join(MANAGER_DIR, "scripts"))

from job_cfg import parse_job


def artifact_only_dirs(src: str, repo: str) -> list[str]:
    """Rel paths (``<repo>/...``) of the entries under ``src`` that Ray jobs exclude and fetch as artifacts.

    Args:
        src: The repo checkout or worktree the job mounts.
        repo: The repo name, i.e. its directory under the resources dir.

    Returns:
        Sorted rel paths matching ``**/policies/*/*/*`` (dirs and files) and ``**/style_data``.
    """
    found = []
    for root, dirs, files in os.walk(src):
        parts = [] if root == src else os.path.relpath(root, src).split(os.sep)
        if len(parts) >= 3 and parts[-3] == "policies":
            found += ["/".join([repo, *parts, e]) for e in [*dirs, *files] if e not in SKIP_DIRS]
            dirs[:] = []
            continue
        keep = []
        for d in sorted(dirs):
            if d in SKIP_DIRS:
                continue
            if d == "style_data":
                found.append("/".join([repo, *parts, d]))
            else:
                keep.append(d)
        dirs[:] = keep
    return sorted(found)


def mounted_sources(wt: str) -> list[tuple[str, str]]:
    """(source path, repo) for every workspace repo, using ``resources/<repo>/worktrees/<wt>`` where it exists."""
    from worktree_env import set_worktree, workspace_repos

    return [(set_worktree(RESOURCES, r, wt) or os.path.join(RESOURCES, r), r) for r in workspace_repos(RESOURCES)]


def _artifacts_module() -> ModuleType:
    if "hcrl_artifacts_preflight" not in sys.modules:
        path = os.path.join(RESOURCES, "hcrl_isaaclab", "hcrl_isaaclab", "utils", "artifacts.py")
        spec = importlib.util.spec_from_file_location("hcrl_artifacts_preflight", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["hcrl_artifacts_preflight"]


def _published_rel_paths() -> set[str]:
    specs = _artifacts_module().discover()
    return {s.rel_path for s in specs} | {r for s in specs for r in s.extra_rel_paths}


def _published_digests(rels: list[str]) -> dict[str, tuple[str, list[str]]]:
    """rel path -> (artifact ``name:version`` the job fetches, its files' W&B digests) for each published rel."""
    import wandb

    module = _artifacts_module()
    by_rel = {r: s for s in module.discover() for r in (s.rel_path, *s.extra_rel_paths)}
    api, out = wandb.Api(), {}
    for rel in rels:
        if rel in by_rel:
            s = by_rel[rel]
            art = api.artifact(f"{module._project()}/{s.key}:{s.version}")
            entries = art.manifest.entries.items()
            digests = sorted(e.digest for name, e in entries if not name.lower().endswith(DOC_SUFFIXES))
            out[rel] = (f"{s.key}:{s.version}", digests)
    return out


def has_lfs_pointer(path: str) -> bool:
    """True if a file at ``path`` (or under it) is a git-lfs pointer rather than its content."""
    files = [path] if os.path.isfile(path) else [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs]
    for f in files:
        with open(f, "rb") as fh:
            if fh.read(40).startswith(b"version https://git-lfs.github.com/spec/"):
                return True
    return False


DOC_SUFFIXES = (".md", ".rst")  # documentation beside the weights: never what a job loads, so not compared


def local_digests(path: str) -> list[str]:
    """W&B-style digests (base64 md5) of every file at ``path`` (a file, or a dir walked recursively), docs left out."""
    files = [path] if os.path.isfile(path) else [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs]
    files = [f for f in files if not f.lower().endswith(DOC_SUFFIXES)]
    return sorted(_digest(f) for f in files)


def _digest(path: str) -> str:
    """The digest W&B gives the file at ``path`` (base64 md5)."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return base64.b64encode(h.digest()).decode()


def _jobs(job_args: tuple[str, ...]) -> list[list[str]]:
    """The arguments of each job in ``job_args``, which ``*`` separates."""
    jobs: list[list[str]] = [[]]
    for token in job_args:
        if token == "*":
            jobs.append([])
        else:
            jobs[-1].append(token)
    return [job for job in jobs if job]


@functools.cache
def job_cfgs(job_args: tuple[str, ...], wt: str) -> str | None:
    """The serialized cfgs of every job in ``job_args`` (``*`` separates jobs), or None, with a warning, if unknown.

    Args:
        job_args: The arguments of the job command.
        wt: The worktree set the job mounts, or empty.
    """
    from worktree_env import select

    jobs = _jobs(job_args)
    if not jobs or not all(parse_job(job)[0].task for job in jobs):
        print("[WARN] preflight: cannot tell which entries this job needs (a script, or no --task); assuming all.",
              file=sys.stderr)  # fmt: skip
        return None
    print("[INFO] preflight: building the job's cfgs to see which entries it needs...", flush=True)
    path = os.pathsep.join(p for p in (select(wt)[0] if wt else "", os.environ.get("PYTHONPATH", "")) if p)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "job_cfg.py")
    blobs = []
    for job in jobs:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cfgs")
            try:
                res = subprocess.run([sys.executable, script, out, *job], cwd=tmp, env={**os.environ, "PYTHONPATH": path},
                                     capture_output=True, text=True, timeout=CFG_TIMEOUT_S)  # fmt: skip
                error = (res.stderr.strip().splitlines() or [f"exit {res.returncode}"])[-1]
            except subprocess.TimeoutExpired:
                error = f"no result in {CFG_TIMEOUT_S} s"
            if not os.path.isfile(out):
                print(f"[WARN] preflight: could not build the job's cfgs ({error}); assuming it needs every entry.",
                      file=sys.stderr)  # fmt: skip
                return None
            with open(out) as f:
                blobs.append(f.read())
    return "\n".join(blobs)


def references(blob: str, rel: str) -> bool:
    """Whether the serialized cfgs name the path ``rel`` or one under it.

    Matched below the repo dir: a worktree's checkout, and the paths in its cfgs, sit under another root.
    """
    return bool(re.search(re.escape("/" + rel.split("/", 1)[-1]) + r"(?![\w.\-])", blob))


def needed(rels: list[str], job_args: tuple[str, ...], wt: str) -> list[str]:
    """The entries of ``rels`` that the job's cfgs reference; all of them when its cfgs are unknown."""
    if not rels or (blob := job_cfgs(job_args, wt)) is None:
        return rels
    used = [r for r in rels if references(blob, r)]
    if skipped := [r for r in rels if r not in used]:
        print(f"[INFO] preflight: the job does not use {', '.join(skipped)}; not checking.")
    return used


def _changed(spec: Any) -> bool:
    """Whether the local files of a managed artifact, docs left out, differ from its published version's."""
    import wandb

    module = _artifacts_module()
    entries = wandb.Api().artifact(f"{module._project()}/{spec.key}:{spec.version}").manifest.entries
    published = {name: e for name, e in entries.items() if not name.lower().endswith(DOC_SUFFIXES)}
    local = {name: f for f, name in module._upload_files(spec.dest) if not name.lower().endswith(DOC_SUFFIXES)}
    return local.keys() != published.keys() or any(
        os.path.getsize(f) != published[name].size or _digest(f) != published[name].digest for name, f in local.items()
    )


def sync_artifacts(command: str = "", *args: str) -> None:
    """Upload each managed artifact that the job needs and whose local files, docs left out, changed.

    A failure only warns: the job then runs on the published version.

    Args:
        command: The ray_interface.sh command; for one outside ``CFG_COMMANDS`` every changed artifact counts as needed.
        args: The command's arguments.
    """
    if not os.path.isfile(os.path.join(WORKSPACE_DIR, "scripts", ".env.wandb")):
        print("[INFO] sync: no scripts/.env.wandb names the W&B account to upload to; uploading none.")
        return
    try:
        module = _artifacts_module()
        present = [s for s in module.discover() if module._present(s.dest)]
    except Exception as exc:
        print(f"[WARN] sync: could not list W&B artifacts ({exc}); uploading none.",
              file=sys.stderr)  # fmt: skip
        return
    changed, unchanged = [], 0
    for spec in present:
        try:
            if _changed(spec):
                changed.append(spec)
            else:
                unchanged += 1
        except Exception as exc:  # e.g. git-lfs pointers in place of the data
            print(f"[WARN] sync: not uploading {spec.key} ({exc})", file=sys.stderr)
    if changed:
        blob = job_cfgs(args if command in CFG_COMMANDS else (), os.environ.get("WT", ""))
        named = set()
        if blob is not None:  # else perhaps a script, whose flags of these names may mean something else
            named = {key for job in _jobs(args) for key in (parse_job(job)[0].resources or "").split(",")}
        for spec in changed:
            used = spec.key in named or any(references(blob or "", r) for r in (spec.rel_path, *spec.extra_rel_paths))
            if blob is not None and not used:
                print(f"[INFO] sync: {spec.key} changed here, but the job does not use it; not uploading.")
                continue
            print(f"[INFO] sync: uploading {spec.key} from {spec.dest}", flush=True)
            try:
                module.publish(spec.dest, name=spec.key, tier=spec.tier, extra_paths=spec.extra_dests)
            except Exception as exc:
                print(f"[WARN] sync: could not upload {spec.key} ({exc}); the job uses {spec.version}.",
                      file=sys.stderr)  # fmt: skip
    print(f"[INFO] sync: {unchanged} of {len(present)} managed artifacts here are unchanged.")


def main(command: str = "", *args: str) -> None:
    """Exit 1 listing each artifact-only entry the job needs with no artifact; warn and pass if W&B cannot be read.

    Args:
        command: The ray_interface.sh command; entries the job does not use are told apart only for ``CFG_COMMANDS``.
        args: The command's arguments.
    """
    job_args = args if command in CFG_COMMANDS else ()
    wt = os.environ.get("WT", "")
    sources = mounted_sources(wt)
    from_wt = {repo for src, repo in sources if wt and src.endswith(os.path.join("worktrees", wt))}
    if wt:
        print(f"[INFO] preflight: WT={wt} mounts {', '.join(sorted(from_wt))} from worktrees/{wt}; others from main")
    wanted = [
        (rel, os.path.join(src, os.path.relpath(rel, repo)))
        for src, repo in sources
        for rel in artifact_only_dirs(src, repo)
    ]
    if not wanted:
        return
    try:
        published = _published_rel_paths()
    except Exception as exc:  # cannot verify: the job's own fetch reports a missing artifact by name
        print(f"[WARN] preflight: could not list W&B artifacts ({exc}); not checking.", file=sys.stderr)
        return
    absent = [rel for rel, _ in wanted if rel not in published]
    used = needed(absent, job_args, wt)
    missing = [(rel, local) for rel, local in wanted if rel in used]
    if not missing:
        which = f"all {len(wanted)} artifact-only entries" if not absent else "the artifact-only entries the job needs"
        print(f"[INFO] preflight: {which} are published.")
        in_wt = [(rel, local) for rel, local in wanted if rel.split("/")[0] in from_wt and rel in published]
        _check_worktree_data(in_wt, wt, job_args)
        return
    print(
        "[ERROR] preflight: the job excludes these from its upload, but no W&B artifact provides them:",
        file=sys.stderr,
    )
    for rel, local in missing:
        print(f"  {rel}\n    publish: pls upload-artifacts {local} --rel-path {rel} --tier cache", file=sys.stderr)
    sys.exit(1)


def _check_worktree_data(entries: list[tuple[str, str]], wt: str, job_args: tuple[str, ...]) -> None:
    """Exit 1 if a worktree's artifact-only entry differs from the artifact the job fetches in its place."""
    if not entries:
        return
    pointers = [rel for rel, local in entries if has_lfs_pointer(local)]
    # pointers never match an artifact's bytes; the job would get the published data, unchecked
    if used := needed(pointers, job_args, wt):
        print(f"[ERROR] preflight: WT={wt} holds git-lfs pointers, not data, so it cannot be compared with W&B's:",
              file=sys.stderr)  # fmt: skip
        for rel in used:
            print(f"  {rel}", file=sys.stderr)
        print("  run `git lfs pull` in those worktrees, then submit again.", file=sys.stderr)
        sys.exit(1)
    entries = [(rel, local) for rel, local in entries if rel not in pointers]
    try:
        published = _published_digests([rel for rel, _ in entries])
    except Exception as exc:  # cannot verify: warn, as for the presence check
        print(f"[WARN] preflight: could not read the artifacts' contents ({exc}); not comparing WT={wt} data.",
              file=sys.stderr)  # fmt: skip
        return
    differ = [(rel, published[rel][0]) for rel, local in entries
              if rel in published and local_digests(local) != published[rel][1]]  # fmt: skip
    accepted = {r for r in os.environ.get("WT_DATA_OK", "").split(os.pathsep) if r}  # pls run --wt-data-ok
    for rel, art in [x for x in differ if x[0] in accepted]:
        print(f"[WARN] preflight: WT={wt} differs from {art} at {rel}; --wt-data-ok accepts it, so the job trains on"
              " the published copy.", file=sys.stderr)  # fmt: skip
    differ = [x for x in differ if x[0] not in accepted]
    used = needed([rel for rel, _ in differ], job_args, wt)
    differ = [x for x in differ if x[0] in used]
    if not differ:
        return
    print(f"[ERROR] preflight: WT={wt} holds other data than the W&B artifact a Ray job fetches in its place:",
          file=sys.stderr)  # fmt: skip
    for rel, art in differ:
        print(f"  {rel}  (the job would get {art})", file=sys.stderr)
    print("  Ray excludes these from its upload; run this set where its files ship (a card: pls run --on <host:gpu>"
          f" --wt {wt}, or a SLURM tree), or, when the job does not read them, pass"
          f" --wt-data-ok {' '.join(rel for rel, _ in differ)} to train on the published copy.", file=sys.stderr)  # fmt: skip
    sys.exit(1)


if __name__ == "__main__":
    sync_artifacts(*sys.argv[1:])
    main(*sys.argv[1:])
