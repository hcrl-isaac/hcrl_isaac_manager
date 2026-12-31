#!/usr/bin/env bash

#==
# Configurations
#==

set -e

tabs 4

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

# The code runs from this checkout; its gitignored per-user state (ilab, resources/, .env.ray, .env.wandb,
# workspace.yaml) is the main checkout's when this is a manager worktree without its own.
WORKSPACE_DIR="$( cd "$SCRIPT_DIR/../.." && pwd )"
if [ ! -d "$WORKSPACE_DIR/resources" ]; then
    common="$(git -C "$WORKSPACE_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    [ -n "$common" ] && [ -d "$(dirname "$common")/resources" ] && WORKSPACE_DIR="$(dirname "$common")"
fi
export WORKSPACE_DIR
RAY_ENV_ROOT="$( cd "$SCRIPT_DIR/../.." && pwd )"  # the checkout whose scripts/ray/.env.ray the jobs read
[ -f "$SCRIPT_DIR/.env.ray" ] || RAY_ENV_ROOT="$WORKSPACE_DIR"

# Prefer the ilab venv's python/ray so commands work without activating it first.
VENV_BIN="$WORKSPACE_DIR/ilab/bin"
[ -d "$VENV_BIN" ] && export PATH="$VENV_BIN:$PATH"

#==
# Functions
#==

check_docker_version() {
    if ! command -v docker &> /dev/null; then
        echo "[Error] Docker is not installed! Please check the 'Docker Guide' for instruction." >&2;
        exit 1
    fi
}

# Sync managed large-file resources to W&B so the cluster fetches current versions; failure is non-fatal.
sync_resources() {
    local mgr="$WORKSPACE_DIR" up
    up="$mgr/resources/hcrl_isaaclab/scripts/tools/upload_artifacts.py"
    if [ ! -f "$mgr/scripts/.env.wandb" ] || [ ! -f "$up" ]; then
        return 0
    fi
    echo "[INFO] Syncing managed resources to W&B (refresh)..."
    ( set -a; . "$mgr/scripts/.env.wandb"; set +a; python "$up" ) || echo "[WARN] resource sync failed; submitting with existing artifacts."
}

# Render the job configs from their templates. WT=<name> routes ext_dir + file mounts
# through resources/<repo>/worktrees/<name> wherever one exists.
render_job_configs() {  # render_job_configs <ray_user_id> : into $CONFIG_DIR (this script's dir unless a submit set it)
    local user_id="$1" manager_dir="$WORKSPACE_DIR" venv_py
    venv_py="$manager_dir/ilab/bin/python"
    [ -x "$venv_py" ] || venv_py="python3"
    export WT="${WT:-}"
    export WORKSPACE_FILE_MOUNTS="$("$venv_py" "$SCRIPT_DIR/build_file_mounts.py")"
    WORKSPACE_EXT_DIR="$manager_dir/resources/hcrl_isaaclab/scripts"
    if [ -n "$WT" ] && [ -d "$manager_dir/resources/hcrl_isaaclab/worktrees/$WT" ]; then
        WORKSPACE_EXT_DIR="$manager_dir/resources/hcrl_isaaclab/worktrees/$WT/scripts"
    fi
    [ -n "$WT" ] && echo "[INFO] Worktree set '$WT': ext_dir + mounts via resources/<repo>/worktrees/$WT" >&2
    export WORKSPACE_EXT_DIR
    local cfg
    for cfg in job_config bench_job_config job_config_distributed; do
        RAY_USER_ID="$user_id" MANAGER_DIR="$RAY_ENV_ROOT" \
            envsubst '$RAY_USER_ID $MANAGER_DIR $WORKSPACE_FILE_MOUNTS $WORKSPACE_EXT_DIR' \
            < "$SCRIPT_DIR/tools/$cfg.template.yaml" > "${CONFIG_DIR:-$SCRIPT_DIR}/$cfg.yaml"
    done
}

# Read .env.ray: RAY_USER_ID (whose jobs list/stop/logs show) and RAY_IMAGE (the image setup pushes). A .env.ray
# written before RAY_USER_ID existed names the id UT_EID, which still counts.
load_env_ray() {
    local env_ray="$RAY_ENV_ROOT/scripts/ray/.env.ray"
    if [ ! -f "$env_ray" ]; then
        echo "[ERROR] $env_ray not found. Run 'pls setup --on ray' first." >&2
        exit 1
    fi
    # read in a subshell, so the file's credentials stay out of this shell's environment
    RAY_USER_ID="$( . "$env_ray"; echo "${RAY_USER_ID:-${UT_EID:-}}" )"
    RAY_IMAGE="$( . "$env_ray"; echo "${RAY_IMAGE:-}" )"
    if [ -z "$RAY_USER_ID" ]; then
        echo "[ERROR] $env_ray sets no RAY_USER_ID (your id on the Ray cluster's jobs)." >&2
        exit 1
    fi
}

# The Ray dashboard address: the `ray` pool in scripts/cluster/res/compute.local.toml.
ray_address() {
    python3 "$SCRIPT_DIR/../cluster/res/inventory.py" ray-address
}

# Re-render the job configs before a submit so the mounts match this job's WT, not the one setup saw.
prepare_submit() {
    load_env_ray
    RAY_ADDRESS="$(ray_address)"
    # this submit's own copy: a shared one could be re-rendered by a concurrent submit (another WT) before it is read
    CONFIG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ray-job-config.XXXXXX")"
    trap 'rm -rf "$CONFIG_DIR"' EXIT
    render_job_configs "$RAY_USER_ID"
    # one job at a time: the node's jobs share /workspace/ext (RAY_ALONGSIDE, from `pls run --alongside`, overrides)
    python3 "$SCRIPT_DIR/busy.py" "$RAY_ADDRESS" "$RAY_USER_ID" || exit 1
}

#==
# Main
#==

help() {
    echo -e "\nusage: $(basename "$0") [-h] <command> [<job_args>...] -- Utility for interfacing between IsaacLab and Ray clusters."
    echo -e "\noptions:"
    echo -e "  -h              Display this help message."
    echo -e "\ncommands:"
    echo -e "  setup [--config|--build-only|--push-only]"
    echo -e "                                       Build + push the shared Isaac image to Docker Hub (pulled by the cluster on next"
    echo -e "                                       startup), writing the Ray config files (.env.ray + job configs) first when missing;"
    echo -e "                                       --config only rewrites the config files."
    echo -e "  job [<job_args>]                     Submit a job to the cluster (pls run --on ray -- train)."
    echo -e "  bench [<job_args>]                   Submit an FPS-benchmark job (sweeps num_envs)."
    echo -e "  stop [<run_id>] [<script_args>]      Stop a currently running job."
    echo -e "  list [<script_args>]                 View existing jobs on the cluster."
    echo -e "  logs [<run_id>] [<script_file>]      Print logs from a run."
    echo -e "\nwhere:"
    echo -e "  <job_args> are optional arguments specific to the job command."
    echo -e "  <script_args> are the per-script arguments (see Ray documentation and list_jobs.py)."
    echo -e "\n" >&2
}

while getopts ":h" opt; do
    case ${opt} in
        h )
            help
            exit 0
            ;;
        \? )
            echo "Invalid option: -$OPTARG" >&2
            help
            exit 1
            ;;
    esac
done
shift $((OPTIND -1))

if [ $# -lt 1 ]; then
    echo "Error: Command is required." >&2
    help
    exit 1
fi

command=$1
shift

# Every job-submitting subcommand belongs in this list: it re-renders the job configs and syncs resources.
case "$command" in
    job|job_distributed|run|bench)
        prepare_submit; sync_resources
        # every entry the job needs from W&B artifacts must have one, or the job would only fail on the cluster
        venv_py="$WORKSPACE_DIR/ilab/bin/python"
        [ -x "$venv_py" ] || venv_py="python3"
        ( mgr="$WORKSPACE_DIR"; set -a; [ -f "$mgr/scripts/.env.wandb" ] && . "$mgr/scripts/.env.wandb"
          set +a; "$venv_py" "$SCRIPT_DIR/preflight.py" "$command" "$@" ) || exit 1
        ;;
esac

case $command in
    setup)
        mode="${1:-}"
        case "$mode" in
            "" | --config | --build-only | --push-only) ;;
            *) echo "Error: setup takes --config, --build-only or --push-only, not '$mode'." >&2; exit 1 ;;
        esac
        if [ "$mode" = --config ] || { [ -z "$mode" ] && [ ! -f "$RAY_ENV_ROOT/scripts/ray/.env.ray" ]; }; then
            MANAGER_DIR="$WORKSPACE_DIR"
            if [ ! -f "$MANAGER_DIR/scripts/.env.wandb" ]; then
                echo "[ERROR] $MANAGER_DIR/scripts/.env.wandb not found. Run 'pls deps' first." >&2
                exit 1
            fi
            read -p "Ray user id (tags your jobs; list/stop/logs show only yours): " ray_user_id
            read -p "Docker image the Ray cluster pulls (<registry user>/<name>, e.g. me/isaac-ray): " ray_image
            source "$MANAGER_DIR/scripts/.env.wandb"
            RAY_USER_ID=$ray_user_id RAY_IMAGE=$ray_image envsubst < "$SCRIPT_DIR/tools/.env.ray.template" > "$SCRIPT_DIR/.env.ray"
            render_job_configs "$ray_user_id"
            echo "[INFO] Created Ray config files in $SCRIPT_DIR (.env.ray + job_config/bench_job_config/job_config_distributed .yaml)."
        fi
        [ "$mode" = --config ] && exit 0
        if [ "$mode" != --build-only ]; then
            load_env_ray
            if [ -z "$RAY_IMAGE" ]; then
                echo "[ERROR] set RAY_IMAGE=<registry user>/<name> (the image the Ray cluster pulls) in .env.ray" >&2
                exit 1
            fi
        fi
        if [ "$mode" != --push-only ]; then
            echo "Building the shared Isaac image for Ray"
            check_docker_version
            "$SCRIPT_DIR/../docker/docker_interface.sh" build
        fi
        if [ "$mode" != --build-only ]; then
            docker tag hcrl-isaac:latest "$RAY_IMAGE:latest"
            docker push "$RAY_IMAGE:latest"
        fi
        ;;
    job)
        job_args=("$@")
        echo "[INFO] Executing job command"
        [ ${#job_args[@]} -gt 0 ] && echo -e "\tJob arguments: ${job_args[*]}"
        job_config=${CONFIG_DIR:-$SCRIPT_DIR}/job_config.yaml
        echo "[INFO] Executing job script..."
        RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 python $SCRIPT_DIR/submit_job.py \
            --address "$RAY_ADDRESS" \
            --job_config $job_config \
            --aggregate_jobs ray/wrap_resources.py \
                --gpu_per_worker 1 \
                "${job_args[@]}"
        ;;
    run)
        # A one-off script (eval, render, census) instead of train.py: `run <repo>/<path>.py [args]`, shipped and
        # queued like a job (Ray holds it until a GPU frees), WT=<name> routing the worktree set as for `job`.
        script="${1:-}"; shift || true
        worker="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from job_args import ext_script
print(ext_script(sys.argv[2]))' "$SCRIPT_DIR" "$script")" || exit 1
        repo="${script%%/*}"; rest="${script#*/}"
        mgr="$WORKSPACE_DIR"
        local_copy="$mgr/resources/$repo/$rest"
        wt="${WT:-}"
        [ -n "$wt" ] && [ -d "$mgr/resources/$repo/worktrees/$wt" ] && local_copy="$mgr/resources/$repo/worktrees/$wt/$rest"
        [ -f "$local_copy" ] || { echo "[ERROR] no $local_copy to ship" >&2; exit 1; }
        echo "[INFO] Running $script on the Ray cluster ($worker)"
        RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 python $SCRIPT_DIR/submit_job.py \
            --address "$RAY_ADDRESS" \
            --job_config "${CONFIG_DIR:-$SCRIPT_DIR}/job_config.yaml" \
            --python_script "$worker" \
            --aggregate_jobs ray/wrap_resources.py \
                --gpu_per_worker 1 \
                "$@"
        ;;
    job_distributed)
        # One Ray submission spawning a sub-job per GPU node (torchrun_wrapper.py -> train.py --distributed).
        job_args=("$@")
        echo "[INFO] Executing distributed job command"
        [ ${#job_args[@]} -gt 0 ] && echo -e "\tJob arguments: ${job_args[*]}"
        job_config=${CONFIG_DIR:-$SCRIPT_DIR}/job_config_distributed.yaml
        echo "[INFO] Executing distributed job script..."
        RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 python $SCRIPT_DIR/submit_job.py \
            --address "$RAY_ADDRESS" \
            --job_config $job_config \
            --aggregate_jobs ray/wrap_resources.py \
                --gpu_per_worker 1 \
                "${job_args[@]}"
        ;;
    bench)
        job_args=("$@")
        echo "[INFO] Executing bench command"
        [ ${#job_args[@]} -gt 0 ] && echo -e "\tBench arguments: ${job_args[*]}"
        job_config=${CONFIG_DIR:-$SCRIPT_DIR}/bench_job_config.yaml
        echo "[INFO] Executing bench script..."
        RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 python $SCRIPT_DIR/submit_job.py \
            --address "$RAY_ADDRESS" \
            --job_config $job_config \
            --aggregate_jobs ray/wrap_resources.py \
                --gpu_per_worker 1 \
                "${job_args[@]}"
        ;;
    stop)
        job_id=$1
        shift
        stop_args="$@"
        load_env_ray
        RAY_ADDRESS="$(ray_address)"
        if python $SCRIPT_DIR/list_jobs.py --address "$RAY_ADDRESS" --user_id "$RAY_USER_ID" --check_id $job_id; then
            ray job stop --address "$RAY_ADDRESS" $job_id $stop_args
        else
            echo "[ERROR] The specified job $job_id cannot be stopped."
            echo "[ERROR] Only running jobs started by you can be cancelled."
            echo "[ERROR] You can view these jobs with \`pls jobs --on ray\`." 
            exit 1
        fi
        ;;
    list)
        list_args="$@"
        load_env_ray
        RAY_ADDRESS="$(ray_address)"
        python $SCRIPT_DIR/list_jobs.py --address "$RAY_ADDRESS" --user_id "$RAY_USER_ID" $list_args
        ;;
    logs)
        job_id=$1
        shift 1
        logs_args="$@"
        load_env_ray
        RAY_ADDRESS="$(ray_address)"
        if python $SCRIPT_DIR/list_jobs.py --address "$RAY_ADDRESS" --user_id "$RAY_USER_ID" --all_statuses --check_id $job_id; then
            ray job logs --address "$RAY_ADDRESS" $job_id $logs_args
        else
            echo "[ERROR] The specified job $job_id cannot be stopped."
            echo "[ERROR] You may only view the logs of jobs started by you."
            echo "[ERROR] You can view these jobs with \`pls jobs --on ray list --all_statuses\`." 
            exit 1
        fi
        ;;
    *)
        echo "Error: Invalid command: $command" >&2
        help
        exit 1
        ;;
esac
