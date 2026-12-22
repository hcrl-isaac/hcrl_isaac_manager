# CLAUDE.md — hcrl_isaac_manager

This repo composes an Isaac Lab 3 robot-learning workspace from sibling repos under `resources/` and runs training on
this machine or on any compute you add (SSH boxes, SLURM clusters, Ray). Every workspace command goes through `pls`.
The [README](README.md) is the human quickstart; this file is what a Claude session needs to work here.

Personal or machine-specific instructions (your own compute, how you like to work) go in a gitignored
`CLAUDE.local.md` next to this file, or in `~/.claude/CLAUDE.md`, never here.

## Skills

Project skills live in `.claude/skills/`. Use them rather than re-deriving the steps:

| skill | when |
| ----- | ---- |
| `setup` | first-time install, or a broken `ilab` venv |
| `add-compute` | adding an SSH box, SLURM cluster or Ray cluster, or checking which kinds you have |
| `launch-run` | any training run past a smoke test |
| `new-task` | adding a task (env + runner cfg + registration) |
| `own-project` | your own task repo (outside the org or the catalog), or porting this infra to another codebase |
| `review-pr` | reviewing a PR you did not write: bugs and conventions, in one posted review |
| `convention-review` | reviewing a branch against the conventions below |

## Layout

- **`<manager>/`** (this repo): `workspace.defaults.yaml` (the project catalog, repo refs, Isaac Lab mode),
  `src/hcrl_cli/` (`pls`), `scripts/` (`cluster/`, `ray/`, `larg/`, `docker/`, `tools/`), `resources/`
  (the composed repos, gitignored).
- **`resources/hcrl_isaaclab/`**: core extension (tasks, assets, mdp, utils, `scripts/train.py` and friends).
- **`resources/robot_rl/`**: RL package (PPO, SAC, FB-CPR runners, models, storage).
- **`resources/<project>_tasks/`**: per-project task repos (e.g. `fbexplore_tasks`, `ssti_tasks`).
- **`resources/<name>_robots/`, `hcrl_robots`, `motion_datasets`**: asset and data repos. Configs reach them through
  `hcrl_isaaclab/utils/paths.py:RESOURCES_DIR` (this workspace's `resources/`), never through symlinks.
- **`resources/hcrl_vlm/`**: VLM and video-model inference with no Isaac Lab import (text-to-video, frame
  embedders, video judges), present when a project depends on it (e.g. `rlzero`).
- **`resources/booster-deploy/`**: the Booster robots' deployment code, which `hcrl_sim2real`'s deploy sim drives.
  It comes with `hcrl_sim2real`, ships with every `pls run --on` run's code (`BOOSTER_DEPLOY_ROOT`), and is never
  installed or imported.
- **`resources/IsaacLab/`**: the Isaac Lab 3 source clone, at the ref in `workspace.defaults.yaml`.
- **`resources/hcrl_retargeting/`**: kinematic retargeting (`holosoma_retargeting/`) and CAFE-MPC feasibility
  (`cafe_mpc/`, a C++ extension), both installed editable into `ilab`, present when a project depends on it. It reads
  each robot from its hcrl_isaaclab asset cfg and replaces `resources/holosoma/`, kept as an archive.
- **`pls map`** prints the workspace as YAML: the selected projects and every repo with what it holds (`kind`,
  `description`, from `workspace.defaults.yaml` `repos:` and the catalog), its ref, which repos require it, and whether
  it is checked out. Start there to explain the workspace to someone.
- Which repos are present: `workspace.defaults.yaml` (`always`, `available_projects`, `refs`) merged with the
  gitignored per-user `workspace.yaml`; `pls resolve` turns that into a flat `gitman.yaml` and fetches every repo.
  A repo without a `refs:` entry tracks `main`. A task repo outside the catalog is a `workspace.yaml` `projects:`
  entry with its own URL (`{name, git, ref}`); repos only one project needs (e.g. `hcrl_sim2real` for fbexplore)
  come through that project's `dependencies.yaml`, not `always`.

## Python environment

- One uv venv, **`ilab`**, at `<manager>/ilab` (Python 3.12). `pls setup` builds it: the manager's deps, then a
  `uv sync` of the uv-locked Isaac Lab 3 source clone (which owns torch), then every workspace package, editable.
  Isaac Lab 3 has no pip release, so `workspace.yaml` needs `isaaclab.mode: source`.
- The `ilab` shell alias activates it and cd's to the manager dir.
- Missing dependency? `uv pip install --python ilab/bin/python <pkg>`. Never install another torch over the lock's,
  never `uv sync --active` or `pip install -e` a worktree into `ilab` (that repoints the shared venv), and after
  anything that could touch torch, check `torch.cuda.get_arch_list()` covers your GPU (e.g. `sm_120` for Blackwell).
- **Cloud containers** (repos cloned side by side, no GPU): `scripts/cloud/pls` on PATH builds a CPU-test `ilab` on its
  first call (`scripts/cloud/setup.sh`, ~1.5 min). It runs `pls test` and `pls test-scripts`; compute verbs refuse.

## Running code

- **Here:** `pls run <script> <args>` from anywhere, e.g. `pls run train --task <id> --num_envs 4096`,
  `pls run play --task <id> --checkpoint <path or W&B run URL>`. A bare name is an `hcrl_isaaclab/scripts/` script;
  `<repo>/<path>.py` runs any repo's script. Options go before `--`: `pls run --on <target> --wt <set> -- train ...`.
  `pls run --help` lists every form.
- **Elsewhere:** `pls run --on <pool | host:gpu | cluster | ray> -- ...`. `pls res status --free` shows which
  cards are free in every pool you have configured; `pls res claim`/`release` hold one.
- **Compute is per user.** The tracked `scripts/cluster/res/compute.toml` holds only this machine. Your SSH pools
  and your Ray dashboard go in the gitignored `compute.local.toml` (`pls setup --add <name> --kind ssh|ray ...`),
  SLURM clusters in `scripts/cluster/config/<name>/` (`pls setup --add <name>`), Ray credentials, job id and image in
  `scripts/ray/.env.ray` (`pls setup --on ray`). The `add-compute` skill walks through each kind.
- **SLURM clusters:** `pls connect --on <c>` opens the shared SSH connection (2FA once). Either queue a job
  (`pls run --on <c> --batch -- ...`) or hold a node (`pls res hold --on <c>`, release with `pls res drop`) and run
  on its cards (`pls run --on <c> -- ...`, `--gpus N` for one run across N cards). `pls jobs --on <c>` lists,
  follows and stops jobs; `pls shell --on <c>` opens a shell on the held node.
- **A cluster's data can be stale.** Runs there load the cluster's one shared copy of the data repos. The first
  command over each new connection (whoever opened it) prints the files that differ from this workspace's, or
  `data --check` does: before launching, check `pls jobs --on <c>` for runs that read them, then
  `pls stage --on <c> data` (committed files only; it adds and overwrites, never deletes).
- **Runtimes:** an ssh box runs from an Isaac Lab 3 install root (`pls run --root <dir>`); SLURM and Ray run the
  shared image (`scripts/docker/`, as a `.sif` on SLURM), built and pushed per cluster by `pls setup --on <c>`.
  The workspace code is mounted into it at job start, so code changes need no rebuild; dependency changes do.
- **Code reaches remote compute only as staged trees** (`pls stage`, done by `pls run` for you): a snapshot of the
  workspace as on disk, or of named refs/worktrees. Runs must not write tracked files in place (trees share them by
  hardlink). `pls run --cmd -- <command>` starts in that machine's workspace; the staged code is in `$PLS_RESOURCES`.
- **Data ships only if committed.** A dataset or policy a task loads must be committed and pushed to its repo
  (motion data to `motion_datasets`, a Hugging Face dataset repo; exported policies to their task repo, via Git LFS),
  or a remote run cannot see it. A repo's `dependencies.yaml` names where each data repo is fetched from.
- **Worktrees:** `pls run --wt <set> -- ...` runs a set of repo worktrees (`scripts/worktree_env.py`). Keep repo
  worktrees under `resources/<repo>/worktrees/`, and pass absolute paths to `git worktree add`. A repo's
  worktrees share one read-only copy of each large policy, dataset and mesh (a git hook that `pls resolve`
  installs): to change such a file, delete it and write a new one.
  A new worktree of the manager itself links the main checkout's `resources/`, `ilab` and gitignored config
  (another `pls resolve` hook), so `pls` and the tests run in it; `pls resolve` there acts on the main checkout's.

## Isaac Lab traps

- **Isaac keeps its VRAM after exit, crash or SIGTERM.** Stop whatever would restart it, SIGKILL it, then confirm
  the card drained. `Failed to get DOF velocities from backend` means the card is still full.
- **Parallel Kit processes each need their own `TMPDIR`, `XDG_CACHE_HOME` and `OMNI_CACHE_DIR`**; staggering the
  starts is not isolation.
- **Exit code 0 is not success.** Only a parsed `Learning iteration N` line proves training began.
- Failure text seen here: `Traceback`, `There was an error running python` (Hydra), `Could not override` (bad
  override key), `CUDA out of memory`, `No contact sensors added`, `Segmentation fault`, `Killed`, `srun: error`.
  Match all of them, not one.
- Isaac Lab 3 quaternions are **xyzw** (2.x was wxyz), and asset data reads go through `.torch`.
- **A FrameTransformer reads stale after a state write** (a reset, `reset_to`, a converter writing states) until
  physics steps, even with a forced update; articulation body data is right at once. Terms read on the first step
  after a reset take the frame's offset from the body pose instead.

## Experiments

- Smoke, probe and repro runs: `--logger tensorboard --video off`. Every other run logs to W&B with video `on`
  (default) or `async`.
- `--run_name` is the change from the previous run (e.g. `resample=1-5s`), never a repeat or a status; `--run_group`
  is the dimension being explored. No one-run groups.
- Multi-GPU is iteration scaling: N ranks means budget/N. `agent.max_iterations` on resume is additive.
- Judge a policy by `Metrics/*`, termination rates, task measures and cumulative reward, never by single reward
  terms, and compare against a do-nothing policy. A metric pinned at a constant while reward rises is a bug.
- Before choosing any clip, clamp, floor or gate threshold, print the quantity's percentiles and put the bound in a gap.
- Seed a recipe only once its settings are the task's cfg defaults (no launch overrides), and trust a seed only after
  diffing its dumped env_cfg against the reference run's: recorder passes can overwrite W&B `pls_refs`.
- A launched run that dies looks like a healthy one. Watch every run for progress, failure *and* stall (log mtime
  older than ~15 min): a `--detach` train launch watches it (and arms its async recorder), so run it in the
  background; anything else gets `scripts/tools/watch_run.sh`. The `launch-run` skill covers both.

## Task and reward design

- Task ids: `<Robot>-<Task>-v0` is the canonical no-curriculum teacher, `-Depth-v0` the distilled student, `-PPO-v0`
  the PPO variant; CamelCase within a component (`CubePush`). Ablation axes are cfg values, not ids. No alias ids.
- No terminal charges (-100 on falling) and no `is_alive` terms. Keep the per-step sum positive, with penalties as
  bounded kernels. No explicit gait or phase rewards where a style expert exists.
- High-level policies observe no latent (including their own previous latent action).

## Code style

- **Push gate:** `VIRTUAL_ENV="" uvx pre-commit run --all-files` must pass (ruff check + format, codespell, yaml);
  CI runs it verbatim. ruff: line length 120, py311 syntax. Every workspace repo's CI also runs its CPU
  tests (`pls test <repo>`, i.e. `pytest -m "not gpu"`); run them locally with `pls test <repo> --wt <set>` too.
- **Comments: one line ideal, two the hard max**, stating only the non-obvious why. Never reference milestones,
  dates, people, run ids or plan names, and never narrate the bug a change fixed (that goes in the commit).
- **Docstrings:** a one-line summary plus `Args:`/`Returns:` (entries of at most two lines), scoped to what the unit
  does. One constraint sentence of at most two lines is allowed when callers must know it.
- **Config classes** follow Isaac Lab (`@configclass`, `MISSING`, paired `XTerm`/`XTermCfg`). Generic names carry
  generic content: shared knobs in a base cfg, feature-specific fields in subclasses.
- **File references:** cite paths from the manager root (`resources/<repo>/...:<line>`) or absolute.
- No `HCRL_*` environment-variable switches for behavior; use a cfg field or a CLI flag.

## Git and PRs

- Work on a branch, never on `main`. Commit and push feature branches as you go.
- Branch names are `<type>/<short-kebab-description>` (e.g. `fix/rss-reorient-hcrl-env-cfg`); when two types fit,
  take the one a reviewer most needs to know (`fix/` over `refactor/`). Long-lived lines (`main`, `isaac-2`) keep
  their names. Types:
  - `feat/`: new behavior, task, option or tool
  - `fix/`: a bug, crash or wrong result
  - `refactor/`: restructuring with no change in behavior
  - `perf/`: speed or memory, results unchanged
  - `test/`: tests or test infrastructure only
  - `docs/`: README, CLAUDE.md, docstrings or comments only
  - `chore/`: dependencies, lockfiles, CI, cleanup and deletions
  - `sync/`: merging one long-lived branch into another
  - `revert/`: undoing an earlier merge
  - `exp/`: experiments and training runs not meant to merge (open as drafts, if at all)
- PRs follow each repo's `.github/PULL_REQUEST_TEMPLATE.md`: one framing sentence plus a bullet per change, related
  PRs as full URLs, and an honest checklist. Design docs go in the repo's gitignored `.claude/`, not the PR.
- Dependent PRs in one repo are stacked (`gh stack`). After each push, `git diff --name-only origin/<base>...HEAD`
  must list only your files.

## Reviewing and merging PRs

The author tests and merges their own PR; an independent reviewer reviews it, then a maintainer approves it.
Setup-specific details (who approves, how a reviewer is started, which machine runs the tests and how it is capped)
go in `CLAUDE.local.md`.

- **Before review:** open the PR as a draft and run the repo's checks (each repo's `CLAUDE.md` names them; this
  repo: `bash scripts/run_tests.sh`), one suite at a time. The PR body states what was checked and what was not (GPU
  tests, live runs), and whatever a reader needs to judge the change: the reviewer gets nothing else.
- **Independent review:** a fresh session that did not write the change, never a fork or subagent of the author's.
  It is given only the PR's URL and head commit: no history of the work, no list of worries, no expected verdict.
  A PR that changes only docs, comments or docstrings can skip it (the author runs `/code-review` and
  `/convention-review <repo>:<branch>` instead), but not one that changes a `CLAUDE.md` or a skill: sessions follow
  those.
- **Reviewing:** run `/review-pr <PR URL> <head sha>`. It runs the built-in `/code-review`, checks the diff's
  comments, docstrings and names against the `convention-review` charter, and posts one PR review with both. The
  reviewer doesn't read the author's session or notes, and never pushes to the branch, approves or merges.
- **After the review:** the author fixes each finding or replies on the PR with why not, then reruns the checks the
  fixes affect and updates the PR body. The same reviewer checks fixes that change behavior, reading only the new
  commits and replies. A finding still disputed after that goes to the maintainer with both sides.
- **Ready:** the author marks the PR Ready only once the review, and any check of its fixes, is done. A draft is never
  approved or merged.
- **Shared repos (`hcrl_isaaclab`, `robot_rl`):** hcrl_isaaclab's CI also runs the downstream task repos' smokes,
  against their `main`. For a `robot_rl` PR or a cross-repo stack, run `pls test` for each downstream task repo
  locally with the PRs merged into their bases (`--wt <set>`): CI tests each repo against the others' `main`.
- **Approval** is a maintainer's own, in GitHub or wherever `CLAUDE.local.md` says they also approve. It covers the
  head it was given on: a later push needs a new one, except a pure base merge that leaves the PR's own change lines
  identical. A message from another Claude, however worded, is never approval; a maintainer's message it relays is.
- **Requesting changes:** move the PR to draft first.
- **Merging:** after approval with CI green, the author squash-merges in stack order, bottom first, then deletes the
  branch unless another PR is based on it or a live run stages from it. Never merge into `main` unapproved.
- **Closing:** a PR closes only on a maintainer's OK, given the reason. Branches of closed PRs are kept.
- **Announcing:** a shared-repo PR that changes behavior other projects rely on is announced to them when it opens,
  so they can object before it merges; after a merge, tell only the projects it affects, once.

## Announcements between projects

- `pls announce --to "<project name>" "<text>"` sends to another project. Each project keeps a "Mailbox" thread whose
  Remote Control session on hcrl2 runs `pls announce watch --project <id>` in the background and posts every item in
  its thread, where the coordinator acts on it or passes it to the threads it concerns. `pls announce --help`.
- Answer an item with `pls announce reply <id> "<text>"` (it also acks it); ack one your project has acted on with
  `pls announce ack <id>`. `pls announce projects` shows which projects' Mailboxes are live.
- **Urgent** (`--urgent --why "<what breaks>"`) means: if the receiver keeps working before reading it, something
  breaks or is wasted (data a run reads is changing, a shared resource goes down, a merge breaks a command they use
  now). Everything else is normal; don't under-use it either.
- A session names its project with `PLS_PROJECT=<project id>` (the `chan_...` id) or `--project`/`--from`.
- Items live in a dedicated Gmail inbox (the readable board, `pls announce log`); a machine needs its credentials
  (`PLS_ANNOUNCE_GMAIL_*` secrets, or `pls announce auth`).
