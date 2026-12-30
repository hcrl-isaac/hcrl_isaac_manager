#!/usr/bin/env bash
# SLURM backend of `pls setup --on|--add`, `pls jobs --on <name>` and `pls run --on <name> --batch`: builds/pushes the shared Isaac .sif,
# lists, tails and stops this profile's jobs, submits batch jobs and drives the dev node. CLUSTER=<name> selects
# config/<name>/.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
CLUSTER="${CLUSTER:-default}"

IMAGE_NAME="${HCRL_IMAGE_NAME:-hcrl-isaac}"
SIF_DIR="${HCRL_SIF_DIR:-${SCRIPT_DIR}/exports}"
SIF_PATH="${SIF_DIR}/${IMAGE_NAME}.sif"
# profiles are gitignored and per user, so a manager worktree has none: it uses the main checkout's (as res does)
CONFIG_DIR="${SCRIPT_DIR}/config"
if [ ! -f "${CONFIG_DIR}/${CLUSTER}/.env.cluster" ]; then
    _common="$(git -C "$SCRIPT_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    _main="$(dirname "${_common:-/nonexistent}")/scripts/cluster/config"
    if [ -n "$_common" ] && [ -f "${_main}/${CLUSTER}/.env.cluster" ]; then CONFIG_DIR="$_main"; fi
fi
CLUSTER_ENV_FILE="${CONFIG_DIR}/${CLUSTER}/.env.cluster"

# Over the persistent SSH master only (cluster_dev.sh opens it): a login here, with no one at the prompt, would answer
# 2FA with an empty code that TACC counts against the token.
SSH_OPTS=(-o ControlMaster=no -o "ControlPath=${HOME}/.ssh/cm/%C" -o BatchMode=yes -o ConnectTimeout=60)

source "${SCRIPT_DIR}/tools/restore_profiles.sh"

source_cluster_env() {
    if [ ! -f "$CLUSTER_ENV_FILE" ]; then
        echo "[ERROR] Cluster config not found: $CLUSTER_ENV_FILE (run 'pls setup --add <name>'). Available:" \
            "$(ls "$CONFIG_DIR" 2>/dev/null | paste -sd, -)." >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    source "$CLUSTER_ENV_FILE"
}

ensure_ssh_master() {
    ssh "${SSH_OPTS[@]}" -O check "$CLUSTER_LOGIN" >/dev/null 2>&1 && return 0
    CLUSTER="$CLUSTER" bash "${SCRIPT_DIR}/cluster_dev/cluster_dev.sh" open >&2
}

# Build the HPC Apptainer (.sif) from the shared docker image (building the image first if needed).
build_sif() {
    command -v apptainer >/dev/null 2>&1 || { echo "[cluster] apptainer not found (see README)." >&2; exit 1; }
    local image="${IMAGE_NAME}:${HCRL_IMAGE_TAG:-latest}"
    docker image inspect "$image" >/dev/null 2>&1 || { echo "[cluster] image $image missing; building"; "${SCRIPT_DIR}/../docker/docker_interface.sh" build; }
    mkdir -p "$SIF_DIR"
    echo "[cluster] apptainer build ${SIF_PATH} from docker-daemon://${image}"
    apptainer build --force "$SIF_PATH" "docker-daemon://${image}"
}

# rsync the built .sif to the cluster (single compressed SquashFS file -- no tar/extract; resumable).
push_sif() {
    source_cluster_env
    [ -f "$SIF_PATH" ] || { echo "[ERROR] $SIF_PATH not built -- run 'setup --build-only' first." >&2; exit 1; }
    echo "[cluster] pushing ${SIF_PATH} -> ${CLUSTER_LOGIN}:${CLUSTER_SIF_PATH}/"
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "mkdir -p '${CLUSTER_SIF_PATH}'"
    rsync -rlptvh --info=progress2 -e "ssh ${SSH_OPTS[*]}" "$SIF_PATH" "${CLUSTER_LOGIN}:${CLUSTER_SIF_PATH}/"
}

# Build the .sif on the cluster (CLUSTER_ARCH=arm64): upload hcrl-isaac.def and its files next to the .sif, then
# `apptainer build --fakeroot` in a batch job with the profile's resources, replacing the .sif only once built. With
# a target (setup --build-only), the image is left at that name beside the .sif, for swap_remote_sif to put in place.
build_remote_sif() {
    source_cluster_env
    local target="${1:-${IMAGE_NAME}.sif}"
    local build="${CLUSTER_SIF_PATH}/build-${IMAGE_NAME}" submit="${CONFIG_DIR}/${CLUSTER}/submit_job_slurm.sh"
    local dockerfile="${SCRIPT_DIR}/../docker/Dockerfile" base flags="" flag value free min="${CLUSTER_BUILD_MIN_FREE_GB:-40}"
    local build_args="" arg
    # the same base image as the docker build, from its ARG, and the same Isaac Lab ref and extras
    base="$(sed -nE 's/^ARG BASE_IMAGE=(.+)/\1/p' "$dockerfile")"
    while IFS= read -r arg; do
        build_args+=" --build-arg '${arg}'"
    done < <("${SCRIPT_DIR}/../docker/docker_interface.sh" isaaclab-args)
    [ -n "$build_args" ] || { echo "[ERROR] no Isaac Lab ref from docker_interface.sh isaaclab-args" >&2; exit 1; }
    for flag in -p -A -q --reservation; do  # the profile's own submission flags, in any spelling
        value="$(python3 "${SCRIPT_DIR}/tools/merge_profile.py" get "$submit" "$flag")"
        [ -n "$value" ] && flags+=" ${flag} ${value}"
    done
    ensure_ssh_master
    # the base, the new .sif and the old one coexist under CLUSTER_SIF_PATH while building
    free="$(CLUSTER="$CLUSTER" bash "${SCRIPT_DIR}/cluster_dev/cluster_dev.sh" __free_gb "$CLUSTER_SIF_PATH" 2>/dev/null || true)"
    if [ -n "$free" ] && [ "$free" -lt "$min" ]; then
        echo "[ERROR] only ${free} GB free at ${CLUSTER_SIF_PATH}; the build needs ${min} (CLUSTER_BUILD_MIN_FREE_GB)" >&2
        exit 1
    fi
    echo "[cluster] uploading the ${CLUSTER_ARCH} recipe to ${CLUSTER_LOGIN}:${build}"
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "mkdir -p '${build}'"
    rsync -tv -e "ssh ${SSH_OPTS[*]}" "${SCRIPT_DIR}/hcrl-isaac.def" \
        "${SCRIPT_DIR}/../docker/requirements.workspace.txt" "${SCRIPT_DIR}/../docker/constraints.workspace.txt" \
        "${SCRIPT_DIR}/../docker/lock_overrides.txt" \
        "${SCRIPT_DIR}/../docker/install-git-lfs.sh" "${SCRIPT_DIR}/../docker/entrypoint.sh" "${CLUSTER_LOGIN}:${build}/"
    # per-job names, so concurrent setups never share a file. Layers cache on scratch, the build unpacks on the node
    local job="#!/bin/bash
set -e
${CLUSTER_MODULE_LOAD:+module load ${CLUSTER_MODULE_LOAD}}
export APPTAINER_CACHEDIR=\"\${SCRATCH:-${build}}/apptainer-cache\" APPTAINER_TMPDIR=\"\${TMPDIR:-/tmp}\"
# site binds and preloads (TACC's XALT) target paths the image under construction lacks
unset SINGULARITY_BINDPATH APPTAINER_BINDPATH SINGULARITYENV_LD_PRELOAD APPTAINERENV_LD_PRELOAD
cd '${build}'
uname -m; apptainer --version
# a pulled base: a docker bootstrap loses the image's linked files when unprivileged
if [ \"\$(cat base.ref 2>/dev/null)\" != '${base}' ]; then
    apptainer pull --force base.sif.\$SLURM_JOB_ID 'docker://${base}'
    mv -f base.sif.\$SLURM_JOB_ID base.sif
    echo '${base}' > base.ref
fi
apptainer build --fakeroot --force${build_args} ${IMAGE_NAME}.sif.partial.\$SLURM_JOB_ID hcrl-isaac.def
mv -f ${IMAGE_NAME}.sif.partial.\$SLURM_JOB_ID '${CLUSTER_SIF_PATH}/${target}'
echo \"[cluster] built ${CLUSTER_SIF_PATH}/${target}\""
    local opts="-N 1 -t ${CLUSTER_BUILD_TIME:-02:00:00} -J ${IMAGE_NAME}-build -o '${build}/build-%j.log'${flags}"
    echo "[cluster] building in a batch job (sbatch ${opts}); it can take ~15 min"
    local rc=0 out id
    out="$(printf '%s\n' "$job" | ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "sbatch --parsable --wait ${opts}")" || rc=$?
    id="$(printf '%s\n' "$out" | grep -oE '^[0-9]+' | tail -1)"
    if [ -z "$id" ]; then
        printf '%s\n' "$out" >&2
        echo "[ERROR] sbatch did not accept the build job (exit ${rc})" >&2; exit "${rc/#0/1}"
    fi
    local log="${build}/build-${id}.log"
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "[ -f '${log}' ] && tail -5 '${log}' || echo '(no log at ${log})'" < /dev/null
    # sbatch --wait exits with the job's status, which can be 255 like a dropped ssh: ask whether the job still runs
    if [ "$rc" -ne 0 ] && [ -n "$(ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "squeue -h -t PENDING,RUNNING -j ${id}" < /dev/null 2>/dev/null)" ]; then
        echo "[ERROR] lost the connection while job ${id} runs; it may still finish: see ${log}" >&2; exit "$rc"
    fi
    [ "$rc" -eq 0 ] || { echo "[ERROR] build job ${id} failed (exit ${rc}); see ${log}" >&2; exit "$rc"; }
}

# Put a --build-only image in place (setup --push-only). A running job keeps the image it opened; only runs started
# after the swap get the new one.
swap_remote_sif() {
    source_cluster_env
    ensure_ssh_master
    local next="${CLUSTER_SIF_PATH}/${IMAGE_NAME}.sif.next"
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "[ -f '${next}' ]" < /dev/null ||
        { echo "[ERROR] no ${next}: build it first with 'setup --build-only'" >&2; exit 1; }
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "mv -f '${next}' '${CLUSTER_SIF_PATH}/${IMAGE_NAME}.sif'" < /dev/null
    echo "[cluster] swapped in ${CLUSTER_SIF_PATH}/${IMAGE_NAME}.sif"
}

# Submit a batch job on the login node: the cluster's submit_job_slurm.sh holds its #SBATCH config and
# runs scripts/cluster/run_singularity.sh in the shared hcrl-isaac.sif.
submit_job() {
    case "$CLUSTER_JOB_SCHEDULER" in
        SLURM) job_script=submit_job_slurm.sh ;;
        PBS)   job_script=submit_job_pbs.sh ;;
        *) echo "[ERROR] Unsupported CLUSTER_JOB_SCHEDULER '$CLUSTER_JOB_SCHEDULER' (SLURM|PBS)" >&2; exit 1 ;;
    esac
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" \
        "cd $CLUSTER_ISAACLAB_DIR && bash scripts/cluster/config/${CLUSTER}/${job_script} \"$CLUSTER_ISAACLAB_DIR\" hcrl-isaac ${*}"
}

cmd_job() {  # job [--tree NAME] [--script PATH] [args] | --cmd COMMAND [args]: on a staged tree (default: the workspace)
    source_cluster_env
    [ -f "$SCRIPT_DIR/../.env.wandb" ] || {
        echo "[ERROR] scripts/.env.wandb not found: a job without W&B credentials cannot log. Create it from" \
            "scripts/tools/.env.wandb.template." >&2
        exit 1
    }
    # the API key: owner-only here, which the copy below carries to the cluster
    chmod go-rwx "$SCRIPT_DIR/../.env.wandb"
    local tree_name="" script="" command="" dev="$SCRIPT_DIR/cluster_dev/cluster_dev.sh"
    while [ $# -gt 0 ]; do
        case "$1" in
            --tree) [ -n "${2:-}" ] || { echo "[ERROR] --tree needs a tree name or <name>-<fingerprint>" >&2; exit 1; }
                    tree_name="$2"; shift 2 ;;
            --script) [ -n "${2:-}" ] || { echo "[ERROR] --script needs the script's path in the container" >&2; exit 1; }
                      script="$2"; shift 2 ;;
            --) shift; break ;;
            --cmd) shift; [ $# -gt 0 ] || { echo "[ERROR] --cmd needs a command" >&2; exit 1; }
                   # goes in the job's env file: sbatch, the job script and the container's shell would each re-split it
                   command="$(printf '%q ' "$@")"; set --; break ;;
            *) break ;;
        esac
    done
    local exe="$CLUSTER_PYTHON_EXECUTABLE"
    if [ -n "$script" ]; then  # this job's script in place of the profile's train.py, keeping any launcher before it
        case "$exe" in
            *scripts/train.py) exe="${exe%scripts/train.py}${script}" ;;
            *) echo "[ERROR] this profile's CLUSTER_PYTHON_EXECUTABLE ($exe) does not end in scripts/train.py," \
                   "so a batch job cannot swap in $script" >&2; exit 1 ;;
        esac
    fi
    ensure_ssh_master
    if [ -z "$tree_name" ]; then
        CLUSTER="$CLUSTER" bash "$dev" stage || { echo "[ERROR] could not stage the workspace" >&2; exit 1; }
        tree_name=default
    fi
    # resolved once: the job runs this tree even if it waits in the queue while newer ones are staged
    local tree; tree="$(CLUSTER="$CLUSTER" bash "$dev" __resolve_tree "$tree_name")" || exit 1
    # one dir per submission: the tree's repos, this cluster's job scripts and the credentials run_singularity.sh reads
    local job_dir="${CLUSTER_ISAACLAB_DIR}/jobs/${CLUSTER}-$(date +"%Y%m%d_%H%M%S")-$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')"
    echo "[INFO] Job dir ${job_dir} on tree ${tree}"
    # a plain mkdir of the leaf: two submissions never share a dir (ln -s into an existing one would nest the link)
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "mkdir -p '${job_dir%/*}' && mkdir '${job_dir}' && \
        mkdir -p '${job_dir}/scripts/cluster/config/${CLUSTER}' && ln -s '${tree}/resources' '${job_dir}/resources'" < /dev/null || exit 1
    local f
    # -R with /./ keeps tools/ in front of build_ext.sh
    rsync -tR -e "ssh ${SSH_OPTS[*]}" "$SCRIPT_DIR/./run_singularity.sh" "$SCRIPT_DIR/./tools/build_ext.sh" \
        "$CLUSTER_LOGIN:${job_dir}/scripts/cluster/" || exit 1
    for f in "$CONFIG_DIR/${CLUSTER}"/submit_job_*.sh; do
        [ -f "$f" ] && { rsync -t -e "ssh ${SSH_OPTS[*]}" "$f" "$CLUSTER_LOGIN:${job_dir}/scripts/cluster/config/${CLUSTER}/" || exit 1; }
    done
    local job_env; job_env="$(mktemp)"
    { cat "$CLUSTER_ENV_FILE"; printf 'CLUSTER_PYTHON_EXECUTABLE=%q\n' "$exe"
        [ -z "$command" ] || printf 'CLUSTER_JOB_COMMAND=%q\n' "$command"; } > "$job_env"
    rsync -t -e "ssh ${SSH_OPTS[*]}" "$job_env" "$CLUSTER_LOGIN:${job_dir}/scripts/cluster/.env.cluster" || { rm -f "$job_env"; exit 1; }
    rm -f "$job_env"
    rsync -tp -e "ssh ${SSH_OPTS[*]}" "$SCRIPT_DIR/../.env.wandb" "$CLUSTER_LOGIN:${job_dir}/scripts/cluster/.env.wandb" || exit 1
    [ ! -f "$SCRIPT_DIR/../.env.base" ] || {
        rsync -t -e "ssh ${SSH_OPTS[*]}" "$SCRIPT_DIR/../.env.base" "$CLUSTER_LOGIN:${job_dir}/scripts/.env.base" || exit 1; }
    echo "[INFO] Submitting job..."
    local out id
    out="$(CLUSTER_ISAACLAB_DIR="$job_dir" submit_job "$@")" || { printf '%s\n' "$out"; exit 1; }
    printf '%s\n' "$out"
    # the tree stays while the job is queued or running: `trees rm` and pruning check squeue for this marker
    id="$(grep -oE 'Submitted batch job [0-9]+' <<< "$out" | grep -oE '[0-9]+$' | tail -1)"
    [ -z "$id" ] || ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" \
        "mkdir -p '${tree}/.in-use' && touch '${tree}/.in-use/${id}.nostep' '${tree}'" < /dev/null  # mtime: last use
}

# this profile's own sbatch flags (e.g. its partition), from submit_job_slurm.sh
profile_flag() {
    python3 "${SCRIPT_DIR}/tools/merge_profile.py" get "${CONFIG_DIR}/${CLUSTER}/submit_job_slurm.sh" "$1" 2>/dev/null
}

check_job_id() {
    [[ "${1:-}" =~ ^[0-9]+(_[0-9]+)?(\.[0-9a-z]+)?$ ]] || { echo "[ERROR] expected a job id, not '${1:-}' (see: list)" >&2; exit 1; }
}

cmd_list() {  # list [squeue args]: this profile's jobs (ours, on its partition)
    source_cluster_env; ensure_ssh_master >&2
    local part; part="$(profile_flag -p)"
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" \
        "squeue --me ${part:+-p ${part}} -o '%.12i %.28j %.9T %.11M %.11l %.5D %R' $*" < /dev/null
}

cmd_logs() {  # logs <job> [tail args]: the job's output file; a finished job's from its work dir and the -o pattern
    source_cluster_env; check_job_id "${1:-}"; ensure_ssh_master >&2
    local job="$1"; shift
    local pattern; pattern="$(profile_flag -o)"; pattern="${pattern:-slurm-%j.out}"
    local tail_args="${*:--n 100}"
    # shellcheck disable=SC2016
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "job=${job}; pattern='${pattern}'; tail_args='${tail_args}'"'
        f="$(scontrol show job "$job" 2>/dev/null | sed -n "s/^ *StdOut=//p")"
        if [ -z "$f" ]; then
            dir="$(sacct -X -n -P -j "$job" -o WorkDir 2>/dev/null | head -1)"
            f="${pattern//%j/${job%%_*}}"; f="${f//%x/*}"; case "$f" in /*) ;; *) f="$dir/$f" ;; esac
            f="$(ls -1 $f 2>/dev/null | head -1)"
        fi
        [ -n "$f" ] && [ -f "$f" ] || { echo "[ERROR] no output file for job $job" >&2; exit 1; }
        echo "[cluster] $f" >&2
        exec tail $tail_args "$f"' < /dev/null
}

cmd_stop() {  # stop <job>...: scancel these jobs
    source_cluster_env
    [ $# -gt 0 ] || { echo "[ERROR] stop needs job ids (see: list)" >&2; exit 1; }
    local j; for j in "$@"; do check_job_id "$j"; done
    ensure_ssh_master >&2
    ssh "${SSH_OPTS[@]}" "$CLUSTER_LOGIN" "scancel $* && echo '[cluster] cancelled $*'" < /dev/null
}

cmd="${1:-help}"
[ $# -gt 0 ] && shift || true

# a profile with CLUSTER_ARCH other than amd64 builds its .sif on the cluster (`setup`), never from this machine
ARCH=""
[ -f "$CLUSTER_ENV_FILE" ] && ARCH="$(bash -c 'source "$1" >/dev/null 2>&1; printf %s "${CLUSTER_ARCH:-}"' _ "$CLUSTER_ENV_FILE")"
case "${ARCH:-amd64}" in
    amd64 | arm64) ;;
    *) echo "[ERROR] ${CLUSTER}: CLUSTER_ARCH must be amd64 or arm64, not '${ARCH}'" >&2; exit 1 ;;
esac
case "${cmd}:${ARCH:-amd64}:${1:-}" in
    *:amd64:*) ;;
    setup:arm64:) build_remote_sif; exit ;;
    setup:arm64:--build-only) build_remote_sif "${IMAGE_NAME}.sif.next"; exit ;;  # built beside the live .sif
    setup:arm64:--push-only) swap_remote_sif; exit ;;
    setup:arm64:*)
        echo "[ERROR] ${CLUSTER} is arm64: 'setup' builds its .sif on the cluster; --build-only leaves it as" \
            "${IMAGE_NAME}.sif.next and --push-only swaps that in" >&2
        exit 1 ;;
esac

case "$cmd" in
    add)         "${SCRIPT_DIR}/add_cluster.sh" "$@" ;;
    setup)
        case "${1:-}" in
            "")           build_sif; push_sif ;;
            --build-only) build_sif ;;
            --push-only)  [ -f "$SIF_PATH" ] || build_sif; push_sif ;;
            *) echo "[ERROR] setup takes --build-only or --push-only, not '$1'" >&2; exit 1 ;;
        esac
        ;;
    list)        cmd_list "$@" ;;
    logs)        cmd_logs "$@" ;;
    stop)        cmd_stop "$@" ;;
    job)         cmd_job "$@" ;;   # `pls run --on <name> --batch`
    -h | --help | help)
        echo "The SLURM backend of pls (CLUSTER=<profile>); run it through:"
        echo "  pls setup --on <cluster> [--build-only|--push-only]  build the shared .sif and push it (arm64: built there;"
        echo "                                                       --build-only parks it, --push-only swaps it in)"
        echo "  pls setup --add <name> [--update]                    create or regenerate a profile"
        echo "  pls jobs --on <cluster> [list|logs <job>|stop <job>]  this profile's batch jobs"
        echo "  pls run --on <cluster> --batch [--tree N | --wt S] -- <script> [args]  submit one"
        echo "  pls run --on <cluster> --batch --cmd -- <command> [args]  submit one running a command"
        ;;
    *) echo "[ERROR] unknown command '$cmd' (try: help)" >&2; exit 1 ;;
esac
