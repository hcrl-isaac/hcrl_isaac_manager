# Using the Ray Servers

## Setup

Make accounts (or use existing accounts):

- A network path to the Ray head's dashboard (port 8265), e.g. [Tailscale](https://tailscale.com/) when the head is on
  a tailnet: install it locally and have the head's owner share the machine with you
- [Github](https://github.com/signup)
- [wandb](https://wandb.ai/signup) (select Models under "What do you want to try first?", if prompted)
- A container registry account (e.g. Docker Hub) for the image the cluster's workers pull

Add the cluster's dashboard as your `ray` pool (it goes in the gitignored `scripts/cluster/res/compute.local.toml`,
where `pls res`, `pls run --on ray` and `pls jobs --on ray` all read it):
```bash
pls setup --add ray --kind ray --address http://<head>:8265
```

## Dependencies

The ray scripts assume that you will be developing on hcrl_isaaclab within manager-installed Isaac Lab.

> Note:
> - All paths below are relative to the `hcrl_isaac_manager` directory.
> - Below assumes you are using `uv` as your package manager. If you use conda, you will need to manually install
> dependencies listed in `pyproject.toml`.
> - Commands below are consistent for Unix-like systems, i.e. Linux and Mac. If running on Windows, some commands may
> be different.

Write the Ray configuration (`scripts/ray/.env.ray`: it asks for `RAY_USER_ID`, the id your jobs are tagged with, and
`RAY_IMAGE`, the `<registry user>/<name>` image the workers pull) and push the shared image with
```bash
pls setup --on ray               # --config: only rewrite the config files; --build-only / --push-only: the image
```

If you have additional non-standard configurations (e.g. additional file mounts, env variables, etc.), you can edit the config files at `ray/.env.ray` and `ray/job_config.yaml`.

Activate the uv environment. You will need to have the environment activated anytime you want to use the ray commands.

```bash
manager  # or `source .venv/bin/activate`
```

Ensure connectivity to the server with

```bash
pls jobs --on ray
```

This should display a blank table, like so:
```
                           Ray Jobs                                                                                                                             
┏━━━━━━━━┳━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━┓
┃ Job ID ┃ User ┃ Start Time ┃ End Time ┃ Status ┃ Entrypoint ┃
┡━━━━━━━━╇━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━┩
└────────┴──────┴────────────┴──────────┴────────┴────────────┘
```

### Upload large assets (first time)

Robot assets, motion datasets, and exported policies are excluded from the per-job upload (they would blow Ray's
size limit) and fetched at runtime as W&B artifacts instead. `pls upload-artifacts` uploads them. Every Ray run
uploads the already published ones whose local files changed (docs alone do not count), if its cfgs reference them
or `--resources` names them; any other changed one is named and left alone. A script, or a job whose cfgs cannot be
built, uploads every changed one.

Then, before submitting, a pre-flight (`scripts/ray/preflight.py`) fails naming any excluded entry (every exported
policy, `**/policies/<task>/<robot>/<name>` whether a dir or a file, and `**/style_data`) that the job needs and
that has no artifact at its path, with the command to publish it. A `train` or `bench` job needs what its `--task`
cfgs reference, with its overrides. A `<repo>/<path>.py` script can load other cfgs than its task's, so it is
checked against every entry in the mounted sources, as is a job without `--task` or whose cfgs cannot be built. A
new export therefore needs publishing before the first Ray job that uses it; Ray's 100 MiB `py_modules` limit is
why exports cannot ship with the code:

```bash
pls upload-artifacts --list                         # what is published, and where it resolves
pls upload-artifacts <path>                         # publish a dir at the path it sits in
pls upload-artifacts <path> --rel-path <rel> --tier cache   # publish from a worktree under the main path
```

Job arguments keep their quoting (`--run_group "push foot contact"` stays one argument). `--wt <name>` mounts
`resources/<repo>/worktrees/<name>` wherever one exists; without it the job runs the shared checkout's branches.

See [Large-file resources](#large-file-resources) for how the runtime resolver fetches them and how to
register a new file.

## Ray Interface

You can access the Ray dashboard at `http://<server_ip>:8265`. The dashboard is view-only, i.e. you cannot cancel jobs
from this interface.

### `pls run --on ray -- train [args]`

- Sends a training job to the server.
    - You can modify the script that runs (e.g. between `train.py` and `play.py`) in the `python_script` field of `job_config.yaml`
- Can be followed by any arguments you'd like to pass to the script (e.g. `--task reach-v0`)

### `pls run --on ray [--wt <set>] -- <repo>/<path>.py [args]`

- Runs a one-off script (an eval, a render, a census) on the cluster instead of `train.py`, shipped exactly like a
  job: the same mounts, artifact fetching and `--wt` worktree routing.
- The script is named inside a shipped repo, e.g.
  `pls run --on ray --wt steady-camera -- hcrl_isaaclab/scripts/video_logger.py --wandb_run <run> --task <task> --num_envs 16`.
- Ray holds the job until a GPU frees, so a busy cluster queues it instead of refusing it. A card run refuses Ray pools
  and points here.

### `pls jobs --on ray stop <job_id>`

- Stop a running job
- Can provide additional arguments (see [`ray job stop` docs](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/cli.html#ray-job-stop))
- You can only stop jobs that have been created by you. If you really want to bypass this, comment out the check in
`scripts/ray/ray_interface.sh`.

### `pls jobs --on ray`

- List your currently running jobs, ascending by start time
- View all users' runs with `--all_users`
- View the status of all runs with `--all_statuses`

### `pls jobs --on ray logs <job_id>`

- Download and print logs for a job
- Can provide additional arguments (see [`ray job logs` docs](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/cli.html#ray-job-logs))
- You can redirect the output to a file with the `>` operator: `pls jobs --on ray logs <job_id> > <file_path>`
- Generally, you can use W&B to view your run logs and metrics. This function is mainly for when your job fails before it can deploy, or if you aren't using W&B

## How it works

1. Currently, each server node runs a modified Isaac Lab docker container with some additional dependencies (ray, git-lfs,
etc.).

2. When a job is sent, file mounts (configured in `scripts/ray/job_config.yaml` as `"/path/on/local/": "/path/on/server"`)
are copied from your local machine to the server. Dependencies are installed in each mount location with `pip install -e .`.
Large files (robot assets, motion datasets, exported policies) are *excluded* from this upload (`excludes` in
`job_config.yaml`) and fetched at runtime as W&B artifacts instead — see [Large-file resources](#large-file-resources).

3. User-specified initialization commands (`init_commands` in `job_config.yaml`), if any, are then executed.

4. The job script (`python_script` in `job_config.yaml`) is executed with any additional CLI args passed by the user. On
startup it fetches the large-file resources its task references, then runs as usual.

5. The script finishes or fails, after which file mounts are deleted (the artifact downloads persist in a cache).

## Large-file resources

Large files — robot assets (`resources/hcrl_robots`, `resources/ssti_robots`), motion datasets
(`resources/motion_datasets`), and exported policies (`tasks/.../policies/<name>`) — are too big to
upload with each job, so they are versioned as **W&B artifacts** and fetched at runtime by the
in-script resolver (`hcrl_isaaclab/utils/artifacts.py`). This is transparent: the resolver downloads
each artifact and symlinks it into the canonical path the configs already reference, so nothing in
the task configs changes. On a machine where the files already exist (local dev) it is a no-op.

Each task only fetches the artifacts it actually references (auto-detected by scanning the resolved
env cfg), so a pure-locomotion run does not pull the multi-GB motion datasets. Downloads land in
`HCRL_ARTIFACT_ROOT` (bind-mounted to a persistent host dir on the cluster), keyed by artifact
version, so they are fetched once and skipped thereafter; queued jobs pinning different versions
never collide.

### Adding / updating a large file

There is no registry to edit: each artifact stores its placement (`rel_path`, `tier`) in its W&B
metadata, and the resolver discovers it. Upload the path once from the manager directory:

```bash
pls upload-artifacts <path> [--tier cache] [--name <existing name>] [--rel-path <rel>]
```

This sources W&B credentials from `scripts/.env.wandb` and runs the uploader in the `ilab` venv. Uploading
under an existing `--name` re-points that artifact; unchanged content is deduped by hash, so re-running is
cheap. A run whose cfg needs a file that is neither present nor published stops at start, naming it.

### Cleanup

`HCRL_ARTIFACT_ROOT` grows over time. Bound the `cache`-tier footprint with
`artifacts.cache_cleanup(max_bytes)` (LRU eviction; `persistent` tier is never auto-pruned). Old
artifact *versions* in W&B can be deleted via the API/UI to reclaim quota.

## Async video logging

The Ray nodes (A100/H100) lack RT cores, so cameras can't run during training. To still get videos,
tag the run with `--video async` and run the async video logger on an RT-capable box. Full flow,
options, and the cron listener are documented in the top-level README:
[Asynchronous Video Logging](../../README.md#asynchronous-video-logging).

## Sharing the cards with work outside Ray

Ray counts GPUs logically, so on its own it would start a job on a card that a process outside Ray (a local run, an
eval) is filling. `scripts/ray/gpu_guard.py` runs on each node after `ray start` and holds the node's card with a
placeholder actor while it is busy (at least 1024 MiB used, as `pls res` counts it) and no Ray job holds it. Jobs then
queue or go to the other node, and the guard releases the card after three quiet polls (30 s each). It never stops a
running job. In the cluster's `cluster.yaml`, ship the script and start it after `ray start` on every node:

```yaml
file_mounts:
  /home/ray_guard/gpu_guard.py: <manager>/scripts/ray/gpu_guard.py
head_start_ray_commands:
  - ...  # ray start --head ...
  - nohup python /home/ray_guard/gpu_guard.py > /tmp/gpu_guard.log 2>&1 &
worker_start_ray_commands:
  - ...  # ray start --address=...
  - nohup python /home/ray_guard/gpu_guard.py > /tmp/gpu_guard.log 2>&1 &
```

A held card shows in `ray status` as a used GPU, and `/tmp/gpu_guard.log` in the node's container logs each change.

## Current Limitations

There are a couple of limitations on the server setup. They may be fixed over time, but if you need one immediately for your research, please let Emily know on Slack.

- **Isaac Lab only** *(plan to fix: no)*. Currently, the server is in an Isaac Lab docker container, so it can *only* run Isaac Lab jobs. If you need more general clusters, use a SLURM cluster (`pls setup --add <name>`).
- **Fixed Isaac Lab** *(plan to fix: if demand)*. The runs assume that Isaac Lab itself is unmodified. If you edit Isaac Lab locally, those changes will not be reflected in the runs.
- **Coarse-grained resource allocation** *(plan to fix: yes)*: Currently, resources are allocated as a single GPU node per job (or multiple GPU nodes per job, if required). Some jobs may require fewer resources (e.g. 50% of the gpu, 20% of memory). We may eventually change this so that we can execute more jobs at once.

## Etiquette

Since we only have two server computers, this means that up to two jobs can run at a time. Please be considerate to other users — keep an eye on your jobs, and please cancel them if they aren't getting results. You can see if other users have queued jobs through the Ray dashboard or with `pls jobs --on ray list --all_users`.
