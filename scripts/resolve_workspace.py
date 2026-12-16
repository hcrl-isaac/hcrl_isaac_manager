#!/usr/bin/env python3
"""Resolve a per-project workspace into a flat, deduped gitman config, then materialize it.

Each repo declares only its direct deps in a ``dependencies.yaml`` (``deps: [{name, git?, ref?, optional?, note?}]``;
``optional: true`` marks data a user may lack access to: it is skipped with a warning, never fatal); they are
resolved by name into one flat ``gitman.yaml`` (all repos siblings under ``resources/``) for ``gitman update``.

The manifest is the committed ``workspace.defaults.yaml`` (``org``, ``always``, ``refs``, ``isaaclab``,
``available_projects``) overlaid with the per-user, gitignored ``workspace.yaml`` (``projects`` +
``isaaclab.mode``, written by ``configure_workspace.py``). With no per-user file, the catalog's
``default: true`` projects are used. A ``projects`` entry is a catalog name, or ``{name, git, ref?}`` for a task repo
outside the catalog (cloned from ``git`` as ``<name>_tasks``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml
from renamed_projects import RENAMED_PROJECTS

MANAGER_DIR = Path(__file__).resolve().parent.parent
RESOURCES = MANAGER_DIR / "resources"
DEFAULTS = MANAGER_DIR / "workspace.defaults.yaml"


def _isaaclab_mode(isaaclab: dict) -> str:
    """Return the IsaacLab install mode (source/none; a legacy pip or ``source: bool`` passes through as given)."""
    if "mode" in isaaclab:
        return isaaclab["mode"]
    return "source" if isaaclab.get("source", True) else "pip"


def _check_projects(projects: list[str], refs: dict, known: set[str], overrides_path: Path) -> None:
    """Exit with a fix-it message if the selection names a project missing from the catalog.

    Args:
        projects: Selected project names.
        refs: Per-repo ref overrides; a pin on a renamed ``<old>_tasks`` repo is reported too.
        known: Project names in the catalog.
        overrides_path: The per-user ``workspace.yaml`` the fix goes in.
    """
    errors = [
        f"`refs:` pins {old}_tasks, which was renamed to {new}_tasks"
        for old, new in RENAMED_PROJECTS.items()
        if f"{old}_tasks" in refs
    ]
    for name in projects:
        if name in known:
            continue
        if name in RENAMED_PROJECTS:
            new = RENAMED_PROJECTS[name]
            errors.append(
                f"project {name!r} was renamed to {new!r} (repo {name}_tasks -> {new}_tasks, task ids {name}/ -> {new}/)"
            )
        else:
            errors.append(f"unknown project {name!r} (available: {', '.join(sorted(known))})")
    if errors:
        fix = "re-run `pls setup` to pick again" if any("unknown" in e for e in errors) else "re-run `pls resolve`"
        sys.exit("[resolve] " + "\n[resolve] ".join(errors) + f"\n[resolve] Update {overrides_path}, or {fix}.")


def project_name(entry: str | dict) -> str:
    """The name of a ``projects`` entry: a catalog name, or the ``name`` of a ``{name, git, ref?}`` entry."""
    return entry["name"] if isinstance(entry, dict) else entry


def own_projects(entries: list) -> dict[str, dict]:
    """The ``{name, git, ref?}`` entries of a ``projects`` list, as name -> ``{git, ref}``.

    Args:
        entries: The per-user ``projects`` list (names and dicts).

    Returns:
        The entries that carry their own git URL; these are not checked against the catalog.
    """
    own = {}
    for e in entries:
        if isinstance(e, dict) and not e.get("name"):
            sys.exit(f"[resolve] a projects entry needs a name: {e!r}")
        if isinstance(e, dict) and e.get("git"):
            own[e["name"]] = {"git": e["git"], "ref": e.get("ref", "main")}
    return own


def retired_checkouts(projects: list[str]) -> list[Path]:
    """Checkouts of renamed projects left under ``resources/`` whose new name is selected."""
    return [
        RESOURCES / f"{old}_tasks"
        for old, new in RENAMED_PROJECTS.items()
        if new in projects and (RESOURCES / f"{old}_tasks").is_dir()
    ]


def retire_renamed(projects: list[str]) -> None:
    """Uninstall renamed projects' old packages from this interpreter and print their checkouts to skip."""
    for old, new in RENAMED_PROJECTS.items():
        if new not in projects:
            continue
        try:
            importlib.metadata.distribution(f"{old}_tasks")
        except importlib.metadata.PackageNotFoundError:
            continue
        print(f"[setup] uninstalling {old}_tasks (renamed to {new}_tasks)", file=sys.stderr)
        subprocess.run(["uv", "pip", "uninstall", "--python", sys.executable, f"{old}_tasks"], check=True)
    for path in retired_checkouts(projects):
        print(path.relative_to(MANAGER_DIR))


def load_manifest(overrides_path: Path) -> dict:
    """Merge the committed defaults with a per-user selection into one flat manifest.

    Args:
        overrides_path: Per-user ``workspace.yaml`` (``projects`` + ``isaaclab.mode``); may be absent.

    Returns:
        A manifest with ``org``, ``always``, ``refs``, ``isaaclab`` (normalized to carry ``mode``:
        pip/source/none), a flat ``projects`` name list and ``own_projects`` (name -> ``{git, ref}`` of the entries
        outside the catalog) -- the shape ``resolve()``/``to_gitman()`` consume.
    """
    defaults = yaml.safe_load(DEFAULTS.read_text()) if DEFAULTS.is_file() else {}
    defaults = defaults or {}
    overrides = (yaml.safe_load(overrides_path.read_text()) or {}) if overrides_path.is_file() else {}

    catalog = defaults.get("available_projects", [])
    projects = overrides.get("projects")
    if projects is None:  # no per-user selection -> catalog defaults
        projects = [p["name"] for p in catalog if p.get("default")]
    elif isinstance(projects, str):
        projects = [projects]
    own = own_projects(projects)
    projects = [project_name(p) for p in projects]
    in_catalog = [p for p in projects if p not in own]
    _check_projects(in_catalog, overrides.get("refs") or {}, {p["name"] for p in catalog}, overrides_path)

    isaaclab = {**defaults.get("isaaclab", {}), **overrides.get("isaaclab", {})}
    # Mode precedence: an explicit per-user choice (mode, or the legacy source bool) wins over the default.
    ov_il = overrides.get("isaaclab", {})
    isaaclab["mode"] = _isaaclab_mode(ov_il if ("mode" in ov_il or "source" in ov_il) else defaults.get("isaaclab", {}))
    return {
        "org": overrides.get("org", defaults.get("org", "hcrl-isaac")),
        "always": defaults.get("always", ["hcrl_isaaclab", "robot_rl"]),
        "refs": {**defaults.get("refs", {}), **overrides.get("refs", {})},
        "isaaclab": isaaclab,
        "projects": projects,
        "own_projects": own,
    }


def _git_url(name: str, org: str, explicit: str | None) -> str:
    """Return the git URL for a dep: the explicit one, else ``git@github.com:<org>/<name>.git``."""
    return explicit or f"git@github.com:{org}/{name}.git"


def _read_deps(repo_dir: Path) -> list[dict]:
    """Read a repo's ``dependencies.yaml`` ``deps`` list (empty if the file or key is absent)."""
    f = repo_dir / "dependencies.yaml"
    if not f.is_file():
        return []
    data = yaml.safe_load(f.read_text()) or {}
    return data.get("deps", []) or []


def _git_ok(repo: Path, *args: str) -> bool:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True).returncode == 0


def diverged(resolved: dict[str, dict], resources: Path = RESOURCES) -> list[tuple[str, str]]:
    """``(repo, ref)`` of each repo on its resolved branch that has diverged from ``origin/<ref>``.

    gitman's update pulls fast-forward only and ignores a failure, so a repo whose upstream history was rewritten
    (a squash, a force-push) stays on its old commits, reported as updated.
    """
    out = []
    for name, spec in sorted(resolved.items()):
        repo, ref = resources / name, spec.get("ref", "main")
        if not (repo / ".git").exists():
            continue
        branch = subprocess.run(
            ["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
        if branch != ref or not _git_ok(repo, "rev-parse", "--verify", "-q", f"origin/{ref}"):
            continue
        ahead = _git_ok(repo, "merge-base", "--is-ancestor", f"origin/{ref}", ref)
        behind = _git_ok(repo, "merge-base", "--is-ancestor", ref, f"origin/{ref}")
        if not ahead and not behind:
            out.append((name, ref))
    return out


def resolve(manifest: dict) -> dict[str, dict]:
    """Resolve the workspace manifest to a flat ``{name: {git, ref}}`` map (deduped, conflict-checked).

    Args:
        manifest: The parsed ``workspace.yaml``.

    Returns:
        A name-keyed map of every repo to check out, with its git URL, ref, and whether it is optional (data a
        user may lack access to) with its note.

    Raises:
        SystemExit: Two repos request the same dependency name at different refs (unresolved conflict).
    """
    org = manifest.get("org", "hcrl-isaac")
    # `refs: {name: ref}` overrides win over the default "main" and over any ref a dependency declares
    refs = manifest.get("refs", {}) or {}
    resolved: dict[str, dict] = {}

    # seed roots: the always-present repos + each selected project's task repo (an own project from its own URL)
    own = manifest.get("own_projects", {}) or {}
    queue = [
        {"name": n, "git": None, "ref": "main", "_via": "always"}
        for n in manifest.get("always", ["hcrl_isaaclab", "robot_rl"])
    ]
    queue += [
        {"name": f"{p}_tasks", "git": None, "ref": "main", "_via": "project", **own.get(p, {})}
        for p in manifest.get("projects", [])
    ]
    while queue:
        dep = queue.pop(0)
        name, via = dep["name"], dep.get("_via", "")
        url = _git_url(name, org, dep.get("git"))
        ref = refs.get(name, dep.get("ref", "main"))
        if name in resolved:
            if resolved[name]["ref"] != ref:
                sys.exit(
                    f"[resolve] dependency conflict: {name!r} requested at both "
                    f"{resolved[name]['ref']!r} and {ref!r}. Pin one ref in workspace.yaml."
                )
            resolved[name]["required_by"].append(via)
            continue
        resolved[name] = {
            "git": url,
            "ref": ref,
            "optional": bool(dep.get("optional")),
            "note": dep.get("note", ""),
            "required_by": [via],
        }
        # recurse into this repo's declared deps (if it is already checked out)
        queue.extend({**d, "_via": name} for d in _read_deps(RESOURCES / name))
    return resolved


PROBE_TIMEOUT_S = 20  # a dropped network or a silent firewall must not hang setup


def reachable(url: str, ref: str) -> bool:
    """Whether ``url`` answers ``git ls-remote`` for ``ref`` without asking for credentials.

    A missing login fails at once instead of prompting: no terminal prompt, no askpass helper, ssh in batch mode. A
    host that never answers counts as unreachable after ``PROBE_TIMEOUT_S``.
    """
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "SSH_ASKPASS": ""}
    env["GIT_SSH_COMMAND"] = f"{env.get('GIT_SSH_COMMAND', 'ssh')} -o BatchMode=yes"
    try:
        r = subprocess.run(
            ["git", "ls-remote", "--exit-code", url, ref], env=env, capture_output=True, timeout=PROBE_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0


HF_HOST = "huggingface.co"


def _git_credential(host: str) -> bool:
    """Whether git has a stored credential for ``host`` (asked without prompting)."""
    # Git Credential Manager opens its own window unless told not to
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "SSH_ASKPASS": "", "GCM_INTERACTIVE": "never"}
    try:
        r = subprocess.run(
            ["git", "credential", "fill"],
            input=f"protocol=https\nhost={host}\n\n",
            env=env,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0 and "password=" in r.stdout


def _hf_cli() -> list[str]:
    """The Hugging Face CLI: on PATH, beside this Python, in the ilab venv, else through uvx."""
    for cand in (shutil.which("hf"), Path(sys.executable).with_name("hf"), MANAGER_DIR / "ilab" / "bin" / "hf"):
        if cand and Path(cand).is_file():
            return [str(cand)]
    return ["uvx", "--from", "huggingface_hub", "hf"]


def hf_login_hint() -> str:
    """The command that lets git read a Hugging Face repo: a credential helper (when git has none) and an hf login."""
    helper = subprocess.run(["git", "config", "--get", "credential.helper"], capture_output=True, text=True)
    pre = "" if helper.stdout.strip() else "git config --global credential.helper store && "
    return f"{pre}hf auth login --add-to-git-credential"


def _hf_login(hint: str) -> bool:
    """Ask, then run ``hf auth login --add-to-git-credential`` (``hf`` through uvx when not installed).

    Returns:
        Whether the login ran; when it did not, the reason and the command to run later have been printed.
    """
    if input("[resolve] log in now? [Y/n] ").strip().lower().startswith("n"):
        print(f"[resolve] skipped. Later: `{hint}`, then `pls resolve` again.")
        return False
    if hint.startswith("git config"):
        ans = input("[resolve] git has no credential helper; save the token in ~/.git-credentials (store)? [y/N] ")
        if not ans.strip().lower().startswith("y"):
            print(f"[resolve] git cannot keep the token without a helper; set one up, then `{hint}`.")
            return False
        subprocess.run(["git", "config", "--global", "credential.helper", "store"], check=False)
    if subprocess.run([*_hf_cli(), "auth", "login", "--add-to-git-credential"], check=False).returncode != 0:
        print(f"[resolve] ERROR hf login failed. Run `{hint}` yourself, then `pls resolve` again.")
        return False
    return True


def hf_login_for_push(resolved: dict[str, dict], asked: set[str], interactive: bool) -> None:
    """Offer a Hugging Face login once when a fetched dep lives there and git holds no token for it.

    A public dataset fetches without one, but pushing bundles to it needs one.
    """
    hf = sorted(n for n, i in resolved.items() if urlparse(i["git"]).hostname == HF_HOST and n not in asked)
    if not hf or _git_credential(HF_HOST):
        return
    asked.update(hf)
    hint = hf_login_hint()
    if not interactive:
        print(f"[resolve] {', '.join(hf)} live on Hugging Face and git has no login for it: `{hint}` to push to them.")
        return
    print(
        f"[resolve] {', '.join(hf)} live on Hugging Face; a login lets git push to them (huggingface.co/settings/tokens)."
    )
    _hf_login(hint)


def hf_access(name: str, info: dict, interactive: bool) -> bool:
    """Try to make an unreachable Hugging Face repo readable: log in (asking first) when git has no credential.

    Returns:
        Whether the repo is readable now. When it is not, the reason and the fix have been printed.
    """
    url = info["git"]
    page = url.removesuffix(".git")
    if _git_credential(HF_HOST):
        print(
            f"[resolve] ERROR {name}: your Hugging Face login has no access to {url} (or its stored token is no longer"
            f" valid: `hf auth login --add-to-git-credential` replaces it). Request access at {page} (or ask its owner),"
            " then run `pls resolve` again."
        )
        return False
    hint = hf_login_hint()
    if not interactive:
        print(f"[resolve] ERROR {name}: {url} needs a Hugging Face login. Run `{hint}`, then `pls resolve` again.")
        return False
    print(
        f"[resolve] {name} comes from {url}, which needs a Hugging Face login (a token from huggingface.co/settings/tokens)."
    )
    if not _hf_login(hint):
        return False
    if reachable(url, info["ref"]):
        print(f"[resolve] {name}: {url} is readable now")
        return True
    print(
        f"[resolve] ERROR {name}: logged in, but this account has no access to {url}. Request access at {page} (or"
        " ask its owner), then run `pls resolve` again."
    )
    return False


def drop_unreachable(resolved: dict[str, dict], warned: set[str], interactive: bool = False) -> dict[str, dict]:
    """Leave out every optional dep whose remote this user can't read, warning once per dep.

    A Hugging Face repo gets a login first (``hf_access``): asked for when ``interactive``, else the command printed.

    Args:
        resolved: The resolved repo map.
        warned: Names already warned about (updated in place).
        interactive: Whether a person can answer prompts (a terminal on stdin and stdout).

    Returns:
        The map without the unreachable optional deps; a required repo is always kept, so its fetch fails loudly.
    """
    kept = {}
    for name, info in resolved.items():
        if info.get("optional") and (name in warned or not reachable(info["git"], info["ref"])):
            if name not in warned and urlparse(info["git"]).hostname == HF_HOST:
                if hf_access(name, info, interactive):  # readable now; later passes probe it again and keep it
                    kept[name] = info
                    continue
                warned.add(name)
                print(f"[resolve] WARNING {name} is not fetched: tasks that load it stop at load")
                continue
            if name not in warned:
                note = f"; {info['note']}" if info.get("note") else ""
                print(f"[resolve] WARNING {name}: no access to {info['git']}; tasks that load it stop at load{note}")
                warned.add(name)
            continue
        kept[name] = info
    return kept


def to_gitman(resolved: dict[str, dict], manifest: dict) -> dict:
    """Render the resolved map as a flat gitman config (everything a sibling under ``resources/``)."""
    sources = []
    if manifest.get("isaaclab", {}).get("mode") == "source":
        rev = manifest["isaaclab"].get("ref", "main")
        sources.append({"repo": "https://github.com/isaac-sim/IsaacLab.git", "name": "IsaacLab", "rev": rev})
    for name, info in sorted(resolved.items()):
        sources.append({"repo": info["git"], "name": name, "rev": info["ref"]})
    return {"location": "resources", "sources": sources, "default_group": "", "groups": []}


def workspace_map(manifest: dict, defaults: dict, resources: Path = RESOURCES) -> dict:
    """A machine-readable map of this workspace: selected projects, and every repo with its role and dependents.

    Args:
        manifest: The merged workspace manifest (``load_manifest``).
        defaults: The parsed ``workspace.defaults.yaml``, whose ``repos`` and ``available_projects`` describe repos.
        resources: Where the repos are checked out.

    Returns:
        ``{"projects": [...], "repos": {name: {...}}}``, ready to dump as YAML.
    """
    described = defaults.get("repos", {}) or {}
    projects = {p["name"]: p for p in defaults.get("available_projects", [])}
    repos = {}
    for name, info in sorted(resolve(manifest).items()):
        entry = dict(described.get(name, {}))
        if name.endswith("_tasks") and name[: -len("_tasks")] in projects:
            entry.setdefault("description", projects[name[: -len("_tasks")]]["description"])
            entry.setdefault("kind", "tasks")
        repo = resources / name
        repos[name] = {
            "description": entry.get("description", ""),
            **{k: v for k, v in entry.items() if k != "description"},
            "ref": info["ref"],
            "git": info["git"],
            "required_by": info["required_by"],
            "optional": info["optional"],
            "checked_out": repo.is_dir(),
            "branch_checked_out": _current_branch(repo),
        }
    return {"projects": manifest.get("projects", []), "repos": repos}


def _current_branch(repo: Path) -> str:
    if not (repo / ".git").exists():
        return ""
    res = subprocess.run(["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=repo, capture_output=True, text=True)
    return res.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        default=str(MANAGER_DIR / "workspace.yaml"),
        help="Per-user selection overlaid on workspace.defaults.yaml (may be absent).",
    )
    ap.add_argument("--update", action="store_true", help="Run `gitman update --skip-changes` after writing.")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Merge working changes in dirty repos without prompting (stash -> update -> stash pop).",
    )
    ap.add_argument(
        "--skip-changes", action="store_true", help="Leave repos with working changes untouched (no prompt)."
    )
    ap.add_argument(
        "--checkout-pin",
        action="store_true",
        help="End with every repo checked out at its gitman-pinned rev instead of restoring the "
        "branch you were on. Working changes are stashed (no prompt) so the checkout can "
        "move; the stash is popped only if your branch already matches the pin, otherwise "
        "it is kept and a recovery command is printed.",
    )
    ap.add_argument(
        "--retire-renamed",
        action="store_true",
        help="Uninstall renamed projects' old packages from this interpreter, print their leftover "
        "checkouts (one per line) and exit. Used by `pls setup` to skip them.",
    )
    ap.add_argument(
        "--isaaclab-extras",
        action="store_true",
        help="Print the IsaacLab uv extras as `--extra NAME` flags and exit. Used by `pls install`.",
    )
    ap.add_argument(
        "--isaaclab-mode", action="store_true", help="Print the merged IsaacLab mode and exit. Used by `pls install`."
    )
    ap.add_argument(
        "--map",
        action="store_true",
        help="Print a YAML map of the workspace (projects, every repo's role, ref and dependents) and exit.",
    )
    args = ap.parse_args()
    if args.map:
        defaults = yaml.safe_load((MANAGER_DIR / "workspace.defaults.yaml").read_text()) or {}
        print(
            yaml.safe_dump(workspace_map(load_manifest(Path(args.manifest)), defaults), sort_keys=False, width=200),
            end="",
        )
        return
    if args.isaaclab_mode:
        print(load_manifest(Path(args.manifest))["isaaclab"]["mode"])
        return
    if args.isaaclab_extras:
        print(" ".join(f"--extra {e}" for e in load_manifest(Path(args.manifest))["isaaclab"].get("extras", [])))
        return
    if args.retire_renamed:
        retire_renamed(load_manifest(Path(args.manifest))["projects"])
        return
    if args.force and args.skip_changes:
        ap.error("--force and --skip-changes are mutually exclusive")
    if args.checkout_pin and args.force:
        ap.error("--force is implied by --checkout-pin (dirty repos are stashed without prompting)")

    manifest = load_manifest(Path(args.manifest))
    for path in retired_checkouts(manifest["projects"]):
        print(
            f"[resolve][WARN] {path.relative_to(MANAGER_DIR)} is a pre-rename checkout. Ray and cluster jobs mount "
            "every resources/*_tasks, so its tasks register twice until it is removed. Move or finish its "
            "worktrees, then delete it.",
            file=sys.stderr,
        )
    out = MANAGER_DIR / "gitman.yaml"
    (MANAGER_DIR / "gitman.yml").unlink(missing_ok=True)  # drop a stale .yml so it can't shadow .yaml
    is_source = manifest.get("isaaclab", {}).get("mode") == "source"

    # an orphaned source clone would be picked up by downstream source-vs-pip detection
    if not is_source:
        isaaclab_dir = RESOURCES / "IsaacLab"
        if isaaclab_dir.exists():
            print(f"[resolve] pip mode: removing orphaned IsaacLab source clone at {isaaclab_dir}")
            shutil.rmtree(isaaclab_dir)

    # gitman update --skip-changes leaves dirty repos behind, so stash them here (prompted, or unprompted
    # with --force / --checkout-pin) and pop after the update.
    stashed: list[tuple[Path, str, bool]] = []  # (repo, pre-update branch, pop after update?)
    branches: list[tuple[Path, str]] = []  # every repo's pre-update branch, restored after the update
    if args.update:
        for name in sorted(resolve(manifest)):
            repo = RESOURCES / name
            if not (repo / ".git").exists():
                continue
            branch = subprocess.run(
                ["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=repo, capture_output=True, text=True
            ).stdout.strip()
            if branch:
                branches.append((repo, branch))
    if args.update and not args.skip_changes:
        resolved_refs = resolve(manifest)
        branch_of = dict(branches)
        for name in sorted(resolved_refs):
            repo = RESOURCES / name
            if not (repo / ".git").exists():
                continue
            dirty = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=repo,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if not dirty:
                continue
            branch = branch_of.get(repo, "")
            pop = True
            if args.checkout_pin:
                merge = True
                pop = branch == resolved_refs[name]["ref"]  # popping onto a moved checkout would misplace the changes
            elif args.force:
                merge = True
            elif sys.stdin.isatty():
                ans = input(f"[resolve] {name} has working changes; merge them onto the updated rev? [y/N] ")
                merge = ans.strip().lower().startswith("y")
            else:
                print(f"[resolve] {name} has working changes; non-interactive -> skipping (use --force to merge).")
                merge = False
            if merge:
                subprocess.run(["git", "stash", "push", "-m", "resolve: pre-update merge"], cwd=repo, check=True)
                stashed.append((repo, branch, pop))
            else:
                print(f"[resolve] leaving {name} untouched (gitman will skip it).")

    # A repo's own deps are readable only once it is checked out, so resolve and update to a fixpoint.
    prev_names: set[str] | None = None
    warned: set[str] = set()
    hf_asked: set[str] = set()
    try:
        while True:
            resolved = resolve(manifest)
            if args.update:  # only a fetch needs access; writing gitman.yaml alone lists everything
                interactive = sys.stdin.isatty() and sys.stdout.isatty()
                resolved = drop_unreachable(resolved, warned, interactive)
                hf_login_for_push(resolved, hf_asked, interactive)
            out.write_text(yaml.safe_dump(to_gitman(resolved, manifest), sort_keys=False))
            names = set(resolved)
            print(f"[resolve] wrote {out} with {len(resolved)} repos: {', '.join(sorted(resolved))}")
            if not args.update or names == prev_names:
                break
            subprocess.run(["gitman", "update", "--skip-changes"], cwd=MANAGER_DIR, check=True)
            prev_names = names
    finally:
        # gitman leaves the pinned checkout: return each repo to its branch (unless --checkout-pin), then
        # pop stashes onto the base they were taken from.
        if not args.checkout_pin:
            for repo, branch in branches:
                cur = subprocess.run(
                    ["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=repo, capture_output=True, text=True
                ).stdout.strip()
                if cur != branch:
                    if subprocess.run(["git", "checkout", branch], cwd=repo).returncode == 0:
                        print(f"[resolve] returned {repo.name} to branch {branch!r} (gitman had checked out the pin).")
                    else:
                        print(f"[resolve] WARNING: could not return {repo.name} to branch {branch!r}.")
        for repo, branch, pop in stashed:
            if not pop:
                where = f"branch {branch!r}" if branch else "a detached HEAD"
                print(
                    f"[resolve] {repo.name}: working changes from {where} were stashed and NOT popped "
                    f"(--checkout-pin moved the checkout). Recover with:\n"
                    f"          git -C resources/{repo.name} checkout {branch or '<your base>'} && "
                    f"git -C resources/{repo.name} stash pop"
                )
                continue
            popped = subprocess.run(["git", "stash", "pop"], cwd=repo)
            if popped.returncode != 0:
                print(
                    f"[resolve] MERGE CONFLICTS in {repo.name}: resolve them, then `git stash drop` "
                    "(the stash is preserved)."
                )

    for name, ref in diverged(resolved) if args.update else []:
        print(
            f"[resolve][WARN] {name}: {ref} has diverged from origin/{ref} (its upstream history was rewritten, or it"
            f" holds commits of its own), so it was NOT updated. Once it holds no work of yours:\n"
            f"          git -C resources/{name} reset --hard origin/{ref}",
            file=sys.stderr,
        )

    mode = manifest.get("isaaclab", {}).get("mode", "source")
    if mode == "source":
        print(f"[resolve] IsaacLab: source mode ({manifest['isaaclab'].get('ref', 'main')} in resources/IsaacLab)")
    elif mode == "none":
        print("[resolve] IsaacLab: none (repos fetched; IsaacLab will not be installed by setup)")
    else:
        print("[resolve][WARN] IsaacLab: pip mode is unsupported on Isaac Lab 3.0; set isaaclab.mode: source")


if __name__ == "__main__":
    main()
