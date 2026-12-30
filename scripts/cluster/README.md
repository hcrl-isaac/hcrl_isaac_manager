# Deploying to HPC Clusters

Utility scripts for running the workspace on SLURM clusters (e.g. NCSA Delta, TACC Stampede3) inside the shared
Apptainer image, following the workflow of the [Isaac Lab docs](https://isaac-sim.github.io/IsaacLab/main/source/deployment/cluster.html).

## Getting started

1. Create your cluster profile:
   ```bash
   pls setup --add <name>
   ```
   The prompts write `scripts/cluster/config/<name>/.env.cluster` and `submit_job_slurm.sh`. Profiles are per-user
   and gitignored; every cluster command snapshots a changed profile into `config/<name>/.backup/` and restores a
   submit script that a checkout deleted from there. Branches that have not merged main still use the old tracked
   profiles and overwrite yours on checkout; your copies stay in `.backup/` and come back on the next cluster command
   after you return. Use a large-quota filesystem for the workspace directory (e.g. `$WORK` on TACC; every job copies
   the workspace there) and `$SCRATCH` for the `.sif` and Isaac Sim cache. For a `*.tacc.utexas.edu` login the
   profile also loads TACC's `tacc-apptainer` module.
2. Regenerate a profile after a template change, keeping your values as defaults (old files are backed up and the
   diff is printed):
   ```bash
   pls setup --add <name> --update
   ```
3. Create `scripts/.env.wandb` from `scripts/tools/.env.wandb.template`; `pls run --batch` refuses to run without it.
4. Build the `.sif` from the shared docker image and push it to the cluster (only needed when the image changes):
   ```bash
   pls setup --on <name>
   ```

## Commands

Every command names the cluster with `--on <name>`, a profile (or `ray`, see [../ray/README.md](../ray/README.md));
leaving `--on` out opens a picker.

| command | what it does |
|---|---|
| `pls setup --on <name>` | build the `.sif` and rsync it to `CLUSTER_SIF_PATH`; with `CLUSTER_ARCH=arm64`, build it on the cluster instead |
| `pls setup --on <name> --build-only` | build the `.sif` only (into `scripts/cluster/exports/`) |
| `pls setup --on <name> --push-only` | rsync an already built `.sif` (reuses the SSH connection) |
| `pls setup --add <name> [--update]` | create or regenerate the profile |
| `pls jobs --on <name> [squeue args]` | this profile's queued and running jobs (yours, on its partition) |
| `pls jobs --on <name> logs <job> [tail args]` | the job's output file, also after it left the queue (default: the last 100 lines; `-f` follows) |
| `pls jobs --on <name> stop <job>...` | cancel jobs |
| `pls res status --on <name>` | the connection, the held node, and this cluster's cards and leases |
| `pls connect`, `res hold`/`drop`, `shell`, `stage` | the connection, a held node and code trees: see [cluster_dev/README.md](cluster_dev/README.md) |

Batch jobs launch through `pls run`:

```bash
pls run --on <name> --batch -- train --task <task-id> [train args]       # stage the workspace as `default`, submit
pls run --on <name> --batch --wt <set> -- train ...                      # stage that worktree set as tree <set>
pls run --on <name> --batch --tree <tree> -- train ...                   # a staged tree as is
pls run --on <name> --batch --cmd -- <command> [args]                    # a command, started in hcrl_isaaclab
```

The job runs the tree as resolved at submission, even if newer trees are staged while it queues, so the `.sif` only
needs a rebuild when dependencies change. Training logs and the job's `slurm-<id>.out` end up in
`CLUSTER_ISAACLAB_DIR/logs`. A job reads and writes `CLUSTER_ISAACLAB_DIR/artifacts` as `/workspace/artifacts`: put
input data no repo carries there, and results to keep (anything else a job writes goes with the node's scratch).

## CPU-only queues

A queue without GPUs is a profile of its own: answer `0` to "GPUs per Node" and the node's core count to the CPUs
prompt. On Stampede3 those are `skx` (48 cores), `icx` (80) and `spr` (112). A profile with the login, workspace and
scratch directories of one you already have shares its connection, staged trees and `.sif`.

```bash
pls setup --add stampede3-skx
pls run --on stampede3-skx --batch --cmd -- python -m holosoma_retargeting ... /workspace/artifacts/<out>
```

- Batch jobs only: a run on a card and `pls res hold` are refused, and `pls res status` lists the queue's jobs.
- The job runs in the same image with no GPU (`CUDA_VISIBLE_DEVICES=""`), no driver libraries and no Isaac Sim caches.
- `hcrl_retargeting`'s `cafe_mpc` is built from the staged tree (a `--wt` set's worktree included) by the first job
  on each CPU type (`tools/build_ext.sh`, ~2 min, needs the node's internet access), into
  `CLUSTER_ISAACLAB_DIR/ext-builds`; later jobs reuse it. If the
  build fails, the job warns and runs without it. Untested on arm64 nodes.
- TACC gives a job whole nodes: have one job work through many clips across its cores. `OMP_NUM_THREADS` is the
  profile's core count, so a job starting its own worker processes should lower it.

## Profile settings (`.env.cluster`)

| var | note |
|---|---|
| `CLUSTER_LOGIN` | `user@login-host` |
| `CLUSTER_ISAACLAB_DIR` | workspace on the cluster (ends in `isaaclab`); job copies and logs |
| `CLUSTER_SIF_PATH`, `CLUSTER_ISAAC_SIM_CACHE_DIR` | scratch locations of the `.sif` and the Isaac Sim cache |
| `CLUSTER_PYTHON_EXECUTABLE` | script (plus fixed args) a `job` runs, e.g. `scripts/train.py` or a `torch.distributed.run` line |
| `CLUSTER_APPTAINER_FLAGS` | extra `apptainer exec` flags; default `--fakeroot`, which TACC needs to read the image's `/opt` and `/isaac-sim` |
| `CLUSTER_MODULE_LOAD` | Lmod module(s) providing apptainer on compute nodes (TACC: `tacc-apptainer`); blank if it is on `PATH` |
| `OMP_NUM_THREADS` | threads per process |
| `CLUSTER_LOGS_DIR` | run logs and checkpoints (default: inside `CLUSTER_ISAACLAB_DIR`); put it on project/scratch storage, not a quota'd home |
| `CLUSTER_TREES_DIR` | staged code trees (default `CLUSTER_ISAACLAB_DIR/trees`); same advice |
| `CLUSTER_MIN_FREE_GB` | `pls stage` and runs on a held node refuse below this much free space (default 10; quota-aware where `quota -s` prints a table) |
| `CLUSTER_CPU_ONLY` | `true` for a queue without GPUs; see above |
| `CLUSTER_ARCH` | `amd64` (default) or `arm64` for aarch64 nodes (TACC Horizon's Grace GB200s); see below |
| `CLUSTER_BUILD_TIME` | wall time of the `arm64` build job (default `02:00:00`) |
| `CLUSTER_BUILD_MIN_FREE_GB` | the `arm64` build refuses below this much free space at `CLUSTER_SIF_PATH` (default 40) |
| `CLUSTER_VKCLAMP_DIR` | where the Vulkan clamp layer is installed; default `${CLUSTER_SIF_PATH}/vkclamp` |

**Rendering on newer drivers.** Drivers 595.71 (Delta) and 615.71 (Stampede3 RTX nodes) make Isaac Sim's RTX
renderer segfault at startup, so every `enable_cameras` run (video, cameras) dies; headless training is fine.
`scripts/cluster/tools/install_vkclamp.sh <cluster>` builds the clamp layer from `scripts/vulkan/` into
`CLUSTER_VKCLAMP_DIR`. `node_exec.sh` and `run_singularity.sh` bind it at `/opt/vkclamp` when it is present and
point the container's `XDG_CONFIG_DIRS` at it, with no image rebuild. `VKCLAMP_DISABLE=1` turns it off. The layer
is an x86 build: it is never bound on an aarch64 node, and `install_vkclamp.sh` refuses an `arm64` profile.

## arm64 clusters (`CLUSTER_ARCH=arm64`)

The x86 docker image cannot run on aarch64 nodes (TACC Horizon's Grace GB200s), so `setup` builds the `.sif` on the
cluster. It uploads `scripts/cluster/hcrl-isaac.def`, the Dockerfile's steps as an Apptainer recipe
(`tests/test_sif_recipe.py` keeps the two in step), checks for `CLUSTER_BUILD_MIN_FREE_GB` free at `CLUSTER_SIF_PATH`,
and runs `apptainer build --fakeroot` in a batch job with the profile's partition, account, QOS and reservation,
waiting for it. The job pulls the Dockerfile's base once (`build-hcrl-isaac/base.sif`, re-pulled when it
changes; a failed pull fails the job) and builds with the docker build's Isaac Lab ref and extras
(`docker_interface.sh isaaclab-args`). The new `.sif` replaces the old one only after the recipe's `%test` passed:
torch is the lock's 2.11.0 CUDA build with `sm_100`, torchvision runs against it, and Isaac Lab, Ray and USD
(`pxr`) import. Each build logs to `build-hcrl-isaac/build-<job>.log`; if the connection drops while it
runs, the job may still finish. `build` and `push` refuse for such a profile.

Isaac Lab's lock resolves torch `+cu130`. On aarch64 the entrypoint preloads the system's and
torch's `libgomp`, without which `import isaacsim` exits.

The job's resources (`-p`, `-A`, `-n`, `--cpus-per-task`, `--time`, mail) are the `#SBATCH` lines of
`submit_job_slurm.sh`; `develop` reuses them for its sentinel.
