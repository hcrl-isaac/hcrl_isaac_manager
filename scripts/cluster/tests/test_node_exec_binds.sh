#!/usr/bin/env bash
# node_exec.sh in tree mode, against a stub apptainer that prints its arguments: staged repos are mounted writable
# with writable logs/outputs/wandb, linked shared repos stay read-write, and the shared mode is unchanged.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/scripts/cluster/cluster_dev" "$T/shared/resources/hcrl_isaaclab" "$T/shared/resources/hcrl_robots" \
    "$T/sif" "$T/cache/docker-isaac-sim" "$T/tmp"
cp "$REPO/scripts/cluster/cluster_dev/node_exec.sh" "$T/scripts/cluster/cluster_dev/"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\nls "%s/shared/trees/t-0123456789/.in-use" 2>/dev/null | sed "s/^/marker /"\necho "envkey $APPTAINERENV_WANDB_API_KEY"\necho "xdg ${APPTAINERENV_XDG_CONFIG_DIRS:-none}"\n' "$T" > "$T/bin/apptainer"
chmod +x "$T/bin/apptainer"
touch "$T/sif/hcrl-isaac.sif"
cat > "$T/env" <<EOF
CLUSTER_SIF_PATH=$T/sif
CLUSTER_ISAAC_SIM_CACHE_DIR=$T/cache/docker-isaac-sim
CLUSTER_ISAACLAB_DIR=$T/shared
EOF
TREE="$T/shared/trees/t-0123456789"
mkdir -p "$TREE/resources/hcrl_isaaclab/logs" "$TREE/resources/hcrl_isaaclab/outputs" "$TREE/resources/hcrl_isaaclab/wandb"
ln -s "$T/shared/resources/hcrl_robots" "$TREE/resources/hcrl_robots"
run() { PATH="$T/bin:$PATH" TMPDIR="$T/tmp" SLURM_JOB_ID=7 SLURM_STEP_ID=3 WANDB_API_KEY=sekret-key NODE_EXEC_ENV="$T/env" bash "$T/scripts/cluster/cluster_dev/node_exec.sh" true; }

fails=0
check() {
    if grep -qxF -- "$2" "$T/out"; then echo "PASS $1"; else echo "FAIL $1 (missing: $2)"; fails=$((fails + 1)); fi
}

NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "staged repo is writable (the artifact resolver re-links inside it)" "$TREE/resources/hcrl_isaaclab:/workspace/ext/hcrl_isaaclab:rw"
check "its logs go to the shared logs dir" "$T/shared/resources/hcrl_isaaclab/logs:/workspace/ext/hcrl_isaaclab/logs:rw"
check "its outputs are writable node-locally" "$T/tmp/cluster_dev_7/tree-rw/t-0123456789/hcrl_isaaclab/outputs:/workspace/ext/hcrl_isaaclab/outputs:rw"
check "its wandb dir is writable node-locally" "$T/tmp/cluster_dev_7/tree-rw/t-0123456789/hcrl_isaaclab/wandb:/workspace/ext/hcrl_isaaclab/wandb:rw"
check "the W&B key reaches the container through its environment" "envkey sekret-key"
check "without an installed clamp layer nothing changes" "xdg none"
mkdir -p "$T/sif/vkclamp" && touch "$T/sif/vkclamp/libvkclamp.so"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "an installed clamp layer is bound read-only" "$T/sif/vkclamp:/opt/vkclamp:ro"
check "a staged tree run binds the NVIDIA Vulkan ICD" "$T/tmp/cluster_dev_7/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json:ro"
check "and its conf dir leads XDG_CONFIG_DIRS" "xdg /opt/vkclamp/conf:/etc/xdg"
rm -rf "$T/sif/vkclamp"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
if grep -v '^envkey ' "$T/out" | grep -q sekret-key; then
    echo "FAIL the W&B key is not on apptainer's command line"; fails=$((fails + 1))
else
    echo "PASS the W&B key is not on apptainer's command line"
fi
check "a linked shared repo stays read-write" "$T/shared/resources/hcrl_robots:/workspace/ext/hcrl_robots:rw"
check "the run holds an in-use marker for its step" "marker 7.3"
check "the shared artifact root is bound writable" \
    "$T/shared/resources/hcrl_isaaclab/.artifacts:/workspace/ext/hcrl_isaaclab/.artifacts:rw"
if [ -z "$(ls -A "$TREE/.in-use")" ]; then echo "PASS the marker is removed on exit"; else echo "FAIL the marker is removed on exit"; fails=$((fails + 1)); fi

PATH="$T/bin:$PATH" TMPDIR="$T/tmp" SLURM_JOB_ID=7 NODE_EXEC_ENV="$T/env" NODE_EXEC_RESOURCES="$TREE/resources" \
    bash "$T/scripts/cluster/cluster_dev/node_exec.sh" true > "$T/out" 2>&1
check "outside a step the marker names the job" "marker 7.nostep"
printf '#!/usr/bin/env bash\nsleep 30 & wait\n' > "$T/bin/apptainer"
PATH="$T/bin:$PATH" TMPDIR="$T/tmp" SLURM_JOB_ID=7 SLURM_STEP_ID=4 NODE_EXEC_ENV="$T/env" NODE_EXEC_RESOURCES="$TREE/resources" \
    bash "$T/scripts/cluster/cluster_dev/node_exec.sh" true > /dev/null 2>&1 &
pid=$!
for _ in $(seq 50); do [ -e "$TREE/.in-use/7.4" ] && break; sleep 0.1; done
kill -TERM "$pid"
wait "$pid" 2>/dev/null
if [ ! -e "$TREE/.in-use/7.4" ]; then echo "PASS SIGTERM removes the marker"; else echo "FAIL SIGTERM removes the marker"; fails=$((fails + 1)); fi
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\n' > "$T/bin/apptainer"

run > "$T/out" 2>&1
check "shared mode binds the shared repo read-write" "$T/shared/resources/hcrl_isaaclab:/workspace/ext/hcrl_isaaclab:rw"
if grep -q "/workspace/[^ ]*:ro$" "$T/out"; then
    echo "FAIL shared mode has no read-only workspace binds"; fails=$((fails + 1))
else
    echo "PASS shared mode has no read-only workspace binds"
fi
ICD_BIND="$T/tmp/cluster_dev_7/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json:ro"
check "the NVIDIA Vulkan ICD is bound read-only" "$ICD_BIND"
if grep -q '"library_path": "libGLX_nvidia.so.0"' "$T/tmp/cluster_dev_7/nvidia_icd.json"; then
    echo "PASS the ICD names the driver library by its bare name"
else
    echo "FAIL the ICD names the driver library by its bare name"; fails=$((fails + 1))
fi

echo "CLUSTER_LOGS_DIR=$T/work_logs" >> "$T/env"
run > "$T/out" 2>&1
check "CLUSTER_LOGS_DIR is bound over the shared repo's logs" "$T/work_logs:/workspace/ext/hcrl_isaaclab/logs:rw"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "and over a staged repo's logs" "$T/work_logs:/workspace/ext/hcrl_isaaclab/logs:rw"

# a tree's own IsaacLab is bound whole, so Isaac Lab finds its root at <root>/source/isaaclab/isaaclab
mkdir -p "$TREE/resources/IsaacLab/source/isaaclab" "$TREE/resources/IsaacLab/apps"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\necho "src ${APPTAINERENV_HCRL_ISAACLAB_SRC:-none}"\n' > "$T/bin/apptainer"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "a tree's IsaacLab checkout is bound whole" "$TREE/resources/IsaacLab:/workspace/IsaacLab:rw"
check "and the entrypoint takes its packages from its source/" "src /workspace/IsaacLab/source"
check "its apps stay where shipped packages look for them" "$TREE/resources/IsaacLab/apps:/workspace/apps:ro"
if grep -q ":/workspace/isaaclab_source" "$T/out"; then
    echo "FAIL source/ alone is not bound (Isaac Lab cannot find its root from it)"; fails=$((fails + 1))
else
    echo "PASS source/ alone is not bound (Isaac Lab cannot find its root from it)"
fi
rm -rf "$TREE/resources/IsaacLab"

# the entrypoint finds only packages at a repo's root
mkdir -p "$TREE/resources/hcrl_retargeting/holosoma_retargeting"
sed -i '$a echo "nested ${APPTAINERENV_PYTHONPATH:-none}"' "$T/bin/apptainer"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "a package below its repo's root is on the container's PYTHONPATH" \
    "nested /workspace/ext/hcrl_retargeting/holosoma_retargeting"
rm -rf "$TREE/resources/hcrl_retargeting"
NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1
check "without one PYTHONPATH is left to the entrypoint" "nested none"
run > "$T/out" 2>&1
check "without one the image's Isaac Lab is used" "src none"

# Kit boot crashes: an immediate segfault (exit 139) is retried once; other failures are not
boots() { run > /dev/null 2>&1; echo "$?:$(wc -l < "$T/calls")"; }
crash_with() { printf '#!/usr/bin/env bash\necho x >> "%s/calls"\n%s\n' "$T" "$1" > "$T/bin/apptainer"; : > "$T/calls"; }
crash_with '[ "$(wc -l < '"$T"'/calls)" -eq 1 ] && exit 139; exit 0'
r=$(boots)
if [ "$r" = "0:2" ]; then echo "PASS a boot segfault is retried once and the retry's exit code returned"; else echo "FAIL boot segfault retry ($r)"; fails=$((fails + 1)); fi
crash_with 'exit 139'
r=$(boots)
if [ "$r" = "139:2" ]; then echo "PASS a second segfault is not retried again"; else echo "FAIL second segfault ($r)"; fails=$((fails + 1)); fi
crash_with 'exit 1'
r=$(boots)
if [ "$r" = "1:1" ]; then echo "PASS other failures are not retried"; else echo "FAIL other failure ($r)"; fails=$((fails + 1)); fi

# --root: the root's venv in a bookworm image pulled into the root, the package repos on PYTHONPATH, no entrypoint
ROOT="$T/isaac3"
mkdir -p "$ROOT/venv/bin" "$TREE/resources/robot_rl" "$TREE/resources/motion_datasets" "$TREE/resources/ssti_robots"
touch "$TREE/resources/ssti_robots/pyproject.toml"  # an asset repo that is also a Python package
printf '#!/bin/sh\n' > "$ROOT/venv/bin/python" && chmod +x "$ROOT/venv/bin/python"
printf '#!/usr/bin/env bash\nif [ "$1" = pull ]; then echo "pulled $3"; touch "$2"; exit 0; fi\nprintf "%%s\\n" "$@"\necho "pythonpath $APPTAINERENV_PYTHONPATH"\necho "preload ${LD_PRELOAD:-none}"\n' > "$T/bin/apptainer"
root_run() { LD_PRELOAD=/xalt.so NODE_EXEC_ROOT="$ROOT" NODE_EXEC_RESOURCES="$TREE/resources" run > "$T/out" 2>&1; }
root_run
check "a missing image is pulled into the root" "pulled docker://python:3.12-bookworm"
check "the run uses the root's image" "$ROOT/bookworm.sif"
check "the root is bound" "$ROOT"
check "the package repos and package asset repos are on PYTHONPATH, pure asset and data repos are not" \
    "pythonpath /workspace/ext/hcrl_isaaclab:/workspace/ext/robot_rl:/workspace/ext/ssti_robots"
check "XALT's preload is dropped" "preload none"
check "staged repos are mounted as in the image" "$TREE/resources/hcrl_isaaclab:/workspace/ext/hcrl_isaaclab:rw"
check "the root's image gets the NVIDIA Vulkan ICD too" "$ICD_BIND"
if grep -q "hcrl-entrypoint\|hcrl-isaac.sif" "$T/out"; then
    echo "FAIL the hcrl-isaac image and entrypoint are not used"; fails=$((fails + 1))
else
    echo "PASS the hcrl-isaac image and entrypoint are not used"
fi
root_run
if grep -q "^pulled" "$T/out"; then echo "FAIL the image is pulled once"; fails=$((fails + 1)); else echo "PASS the image is pulled once"; fi
rm "$ROOT/venv/bin/python"
root_run
r=$?
if [ "$r" -eq 97 ] && grep -q "no Isaac Lab root venv" "$T/out"; then echo "PASS a root without a venv exits 97"; else echo "FAIL a root without a venv ($r)"; fails=$((fails + 1)); fi

if [ "$fails" -ne 0 ]; then
    echo "--- apptainer args"; cat "$T/out"
    exit 1
fi
echo "all checks passed"
