#!/usr/bin/env bash

echo -e "(run_singularity.py): Called on compute node:"
echo -e "\tCurrent isaaclab directory: $1"
echo -e "\tContainer profile: $2"


#==
# Helper functions
#==

setup_directories() {
    # Check and create directories
    for dir in \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/cache/kit" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/cache/ov" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/cache/pip" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/cache/glcache" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/cache/computecache" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/logs" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/data" \
   "${CLUSTER_ISAAC_SIM_CACHE_DIR}/documents" \
   "${JOB_TMPDIR}/tmp"; do
   if [ ! -d "$dir" ]; then
  mkdir -p "$dir"
  echo "(run_singularity.py): Created directory: $dir"
   fi
    done
}


#==
# Main
#==


# get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# use unique tmpdir for each run
JOB_TMPDIR="${TMPDIR:-/tmp}/isaaclab_$SLURM_JOB_ID"

# load variables to set the Isaac Lab path on the cluster
source $SCRIPT_DIR/.env.cluster
source $SCRIPT_DIR/.env.wandb || { echo "(run_singularity.py): no W&B credentials at $SCRIPT_DIR/.env.wandb"; exit 1; }
# .env.base is only present in source mode; default the container paths so `set -u` doesn't trip.
[ -f "$SCRIPT_DIR/../.env.base" ] && source "$SCRIPT_DIR/../.env.base"
CPU_ONLY="${CLUSTER_CPU_ONLY:-false}"
# what the container runs: a `pls run --batch --cmd` command, already shell-quoted, else the python script and its args
RUN="${CLUSTER_JOB_COMMAND:-/isaac-sim/python.sh ${CLUSTER_PYTHON_EXECUTABLE} ${*:3}}"
echo -e "\tCommand: $RUN"
# some clusters ship the container runtime as an Lmod module (e.g. TACC's tacc-apptainer)
if [ -n "${CLUSTER_MODULE_LOAD:-}" ] && command -v module >/dev/null 2>&1; then
    module load $CLUSTER_MODULE_LOAD
fi
: "${DOCKER_ISAACSIM_ROOT_PATH:=/isaac-sim}"
: "${DOCKER_USER_HOME:=/root}"

# make sure that all directories exists in cache directory
mkdir "$JOB_TMPDIR"
echo "(run_singularity.py): Created directory: $JOB_TMPDIR"
# a CPU-only job (CLUSTER_CPU_ONLY) has no use for the Isaac Sim caches: it gets an empty home
if [ "$CPU_ONLY" = true ]; then
    mkdir -p "$JOB_TMPDIR/tmp"
else
    setup_directories
    cp -r $CLUSTER_ISAAC_SIM_CACHE_DIR $JOB_TMPDIR
fi

# Stage a full container home from the cache layout and bind it over ${DOCKER_USER_HOME} as ONE mount.
# Binding the individual dot-dirs fails on clusters whose apptainer cannot create bind points that are
# missing from the image (e.g. TACC compute nodes); the home dir itself always exists in the image.
HOME_DIR="$JOB_TMPDIR/home"
mkdir -p "$HOME_DIR/.cache"
if [ "$CPU_ONLY" != true ]; then
    mkdir -p "$HOME_DIR/.cache/nvidia" "$HOME_DIR/.nv" "$HOME_DIR/.nvidia-omniverse" "$HOME_DIR/.local/share/ov"
    mv "$JOB_TMPDIR/docker-isaac-sim/cache/ov" "$HOME_DIR/.cache/ov"
    mv "$JOB_TMPDIR/docker-isaac-sim/cache/pip" "$HOME_DIR/.cache/pip"
    mv "$JOB_TMPDIR/docker-isaac-sim/cache/glcache" "$HOME_DIR/.cache/nvidia/GLCache"
    mv "$JOB_TMPDIR/docker-isaac-sim/cache/computecache" "$HOME_DIR/.nv/ComputeCache"
    mv "$JOB_TMPDIR/docker-isaac-sim/logs" "$HOME_DIR/.nvidia-omniverse/logs"
    mv "$JOB_TMPDIR/docker-isaac-sim/data" "$HOME_DIR/.local/share/ov/data"
fi

# run logs and checkpoints; a profile points CLUSTER_LOGS_DIR off a quota'd home
LOGS_DIR="${CLUSTER_LOGS_DIR:-$CLUSTER_ISAACLAB_DIR/logs}"
mkdir -p "$LOGS_DIR"
touch "$LOGS_DIR/.keep"

# copy the temporary isaaclab directory with the latest changes to the compute node
cp -r $1 $JOB_TMPDIR
echo "(run_singularity.py) Copied $1 to $JOB_TMPDIR"
# Get the directory name
dir_name=$(basename "$1")

# copy the shared decoupled container (.sif, built by `pls setup --on <cluster>`) to the compute node
SIF_SRC="$CLUSTER_SIF_PATH/$2.sif"
[ -f "$SIF_SRC" ] || SIF_SRC="$CLUSTER_SIF_PATH/hcrl-isaac.sif"
if [ -f "$SIF_SRC" ]; then
    cp "$SIF_SRC" "$JOB_TMPDIR/$2.sif"
    echo "(run_singularity.py) Using container $SIF_SRC"
elif [ -f "$CLUSTER_SIF_PATH/$2.tar" ]; then  # backwards-compat: an exported docker tar
    tar -xf "$CLUSTER_SIF_PATH/$2.tar" -C "$JOB_TMPDIR" || { echo "(run_singularity.py) Tar extraction failed!"; exit 1; }
else
    echo "(run_singularity.py) No container found at $CLUSTER_SIF_PATH ($2.sif / hcrl-isaac.sif / $2.tar)"; exit 1
fi

# Bind all workspace repos into /workspace/ext -- packages AND asset repos (for the in-repo resource
# symlinks); the entrypoint PYTHONPATHs only the packages. (+ IsaacLab source overlay in source mode.)
EXT_BINDS=""
SYNC_DIR="$JOB_TMPDIR/$dir_name"
for d in "$SYNC_DIR"/resources/*/; do
    name="$(basename "$d")"
    [ "$name" = "IsaacLab" ] && continue   # handled by the source overlay below, not /workspace/ext
    EXT_BINDS="$EXT_BINDS -B ${d%/}:/workspace/ext/${name}:rw"
done
# packages below their repo's root, which the image's entrypoint does not look for (worktree_env.py SRC_LAYOUT); it puts
# the repo roots ahead of this
NESTED=""
for p in hcrl_retargeting/holosoma_retargeting holosoma/src/holosoma_retargeting; do
    [ -d "$SYNC_DIR/resources/$p" ] && NESTED="${NESTED:+$NESTED:}/workspace/ext/$p"
done
[ -n "$NESTED" ] && export APPTAINERENV_PYTHONPATH="$NESTED"
if [ -d "$SYNC_DIR/resources/IsaacLab/source" ]; then
    # the whole checkout: Isaac Lab finds its root only as <root>/source/isaaclab/isaaclab (paths.py)
    EXT_BINDS="$EXT_BINDS -B $SYNC_DIR/resources/IsaacLab:/workspace/IsaacLab:rw"
    export APPTAINERENV_HCRL_ISAACLAB_SRC=/workspace/IsaacLab/source
fi
# packages shipped to /workspace/ext/<pkg> read their kit file at ../../../apps = /workspace/apps
[ -d "$SYNC_DIR/resources/IsaacLab/apps" ] && EXT_BINDS="$EXT_BINDS -B $SYNC_DIR/resources/IsaacLab/apps:/workspace/apps:ro"
# data no staged tree carries, and a place for results: like the logs dir, it outlives the job
mkdir -p "$CLUSTER_ISAACLAB_DIR/artifacts"
EXT_BINDS="$EXT_BINDS -B $CLUSTER_ISAACLAB_DIR/artifacts:/workspace/artifacts:rw"

echo "(run_singularity.py) apptainer: $(command -v apptainer || echo 'not found') $(apptainer --version 2>/dev/null)," \
    "flags: '${CLUSTER_APPTAINER_FLAGS:-}', modules: '${CLUSTER_MODULE_LOAD:-}'"
# credentials go in through the environment (apptainer injects APPTAINERENV_*), never argv, which `ps` shows
export APPTAINERENV_WANDB_USERNAME="${WANDB_USERNAME:-}" APPTAINERENV_WANDB_API_KEY="${WANDB_API_KEY:-}"
export APPTAINERENV_PLS_RESOURCES=/workspace/ext
NV="" VK_BINDS="" KIT_BINDS="" BUILD=""
if [ "$CPU_ONLY" = true ]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES=""
    # cafe_mpc's C++ extension is not in the image: built on the node once per source and CPU type, then reused
    if [ -d "$SYNC_DIR/resources/hcrl_retargeting/cafe_mpc" ]; then
        mkdir -p "$CLUSTER_ISAACLAB_DIR/ext-builds"
        EXT_BINDS="$EXT_BINDS -B $CLUSTER_ISAACLAB_DIR/ext-builds:/workspace/ext-builds:rw"
        EXT_BINDS="$EXT_BINDS -B $SCRIPT_DIR/tools/build_ext.sh:/usr/local/bin/build-ext:ro"
        BUILD='if ext="$(bash /usr/local/bin/build-ext /workspace/ext/hcrl_retargeting/cafe_mpc /workspace/ext-builds)"; then '
        BUILD+='export PYTHONPATH="$ext${PYTHONPATH:+:$PYTHONPATH}"; '
        BUILD+='else echo "[run_singularity] WARNING: cafe_mpc did not build; a job that imports it will fail" >&2; fi; '
    fi
else
    NV="--nv"
    KIT_BINDS="-B $JOB_TMPDIR/docker-isaac-sim/cache/kit:${DOCKER_ISAACSIM_ROOT_PATH}/kit/cache:rw"
    # the Vulkan clamp layer (scripts/vulkan/), when installed for this cluster: Isaac Sim's RTX renderer
    # segfaults at startup on drivers that report a UINT64_MAX maxMemoryAllocationSize (595.71, 615.71)
    VKCLAMP_DIR="${CLUSTER_VKCLAMP_DIR:-${CLUSTER_SIF_PATH}/vkclamp}"
    if [ -f "${VKCLAMP_DIR}/libvkclamp.so" ] && [ "$(uname -m)" = x86_64 ]; then  # the layer is an x86 build
        VK_BINDS="-B ${VKCLAMP_DIR}:/opt/vkclamp:ro"
        export APPTAINERENV_XDG_CONFIG_DIRS="/opt/vkclamp/conf:/etc/xdg"
    fi
    # --nv binds the driver's Vulkan library but not its ICD file, which the Isaac Lab 3 image (plain Ubuntu) lacks
    ICD_JSON="$JOB_TMPDIR/nvidia_icd.json"
    # a bare library name: --nv binds the driver libs on the container's search path, never at a host path
    echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}' >"$ICD_JSON"
    VK_BINDS="$VK_BINDS -B ${ICD_JSON}:/etc/vulkan/icd.d/nvidia_icd.json:ro"
    # --nv leaves out the driver's NGX library too, and without it RTX's DLSS denoiser is off: every frame is speckled
    for f in /usr/lib64/libnvidia-ngx.so.1 "/usr/lib/$(uname -m)-linux-gnu/libnvidia-ngx.so.1"; do
        [ -e "$f" ] && VK_BINDS="$VK_BINDS -B $(readlink -f "$f"):/usr/lib/$(uname -m)-linux-gnu/libnvidia-ngx.so.1:ro" && break
    done
fi
apptainer exec ${CLUSTER_APPTAINER_FLAGS:-} \
    -B $HOME_DIR:${DOCKER_USER_HOME}:rw \
    $KIT_BINDS $EXT_BINDS $VK_BINDS \
    -B $JOB_TMPDIR/tmp:/tmp:rw \
    -B $LOGS_DIR:/workspace/ext/hcrl_isaaclab/logs:rw \
    $NV --writable-tmpfs --containall --no-home $JOB_TMPDIR/$2.sif \
    bash -c "export HOME=${DOCKER_USER_HOME} && export OMP_NUM_THREADS=$OMP_NUM_THREADS && export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 && cd /workspace/ext/hcrl_isaaclab && ${BUILD}/usr/local/bin/hcrl-entrypoint $RUN"

EXIT_CODE=$?

# copy resulting cache files back to host
# restore the persistent cache layout from the staged home before syncing it back
if [ "$CPU_ONLY" != true ]; then
    mv "$HOME_DIR/.cache/ov" "$JOB_TMPDIR/docker-isaac-sim/cache/ov"
    mv "$HOME_DIR/.cache/pip" "$JOB_TMPDIR/docker-isaac-sim/cache/pip"
    mv "$HOME_DIR/.cache/nvidia/GLCache" "$JOB_TMPDIR/docker-isaac-sim/cache/glcache"
    mv "$HOME_DIR/.nv/ComputeCache" "$JOB_TMPDIR/docker-isaac-sim/cache/computecache"
    mv "$HOME_DIR/.nvidia-omniverse/logs" "$JOB_TMPDIR/docker-isaac-sim/logs"
    mv "$HOME_DIR/.local/share/ov/data" "$JOB_TMPDIR/docker-isaac-sim/data"
    rsync -azPv $JOB_TMPDIR/docker-isaac-sim $CLUSTER_ISAAC_SIM_CACHE_DIR/..
fi
# clean up tmpdir
rm -rf $JOB_TMPDIR

# sbatch ran inside the code copy, so its slurm-<id>.out lives there: move it to the logs dir (the open file
# keeps receiving output), then remove the copy unless the move failed. A walltime kill skips both.
SLURM_OUT="$1/slurm-${SLURM_JOB_ID}.out"
out_kept=true
if [ -f "$SLURM_OUT" ]; then
    if mv "$SLURM_OUT" "$LOGS_DIR/"; then
        echo "(run_singularity.py): Slurm output moved to $LOGS_DIR/"
    else
        out_kept=false
        echo "(run_singularity.py): could not move $SLURM_OUT; keeping the code copy"
    fi
fi
if $REMOVE_CODE_COPY_AFTER_JOB && $out_kept; then
    rm -rf $1
fi

if [ $EXIT_CODE -eq 0 ]; then
    echo "(run_singularity.py): Success"
else
    echo "(run_singularity.py): Failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE
