#!/usr/bin/env bash
# run_singularity.sh against a stub apptainer that prints its arguments and runs the container's command here: a
# CPU-only job gets no GPU or Isaac Sim setup and cafe_mpc's node build, a GPU job keeps both setups.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/tmp" "$T/sif" "$T/home" "$T/ext/hcrl_isaaclab" "$T/tree/resources/hcrl_isaaclab" \
    "$T/tree/resources/hcrl_retargeting/cafe_mpc"
touch "$T/sif/hcrl-isaac.sif"
# the container's paths, moved under $T
cat > "$T/bin/apptainer" <<EOF
#!/usr/bin/env bash
[ "\$1" = exec ] || exit 0
printf '%s\n' "\$@"
echo "cuda [\${APPTAINERENV_CUDA_VISIBLE_DEVICES-unset}]"
cmd="\${!#}"
cmd="\${cmd//\/workspace\/ext\/hcrl_isaaclab/$T/ext/hcrl_isaaclab}"
cmd="\${cmd//\/usr\/local\/bin\/hcrl-entrypoint/$T/bin/entry}"
cmd="\${cmd//\/usr\/local\/bin\/build-ext/$T/bin/build}"
unset PYTHONPATH
exec bash -c "\$cmd"
EOF
printf '#!/usr/bin/env bash\necho "pythonpath ${PYTHONPATH:-none}"\nprintf "word [%%s]\\n" "$@"\n' > "$T/bin/entry"
printf '#!/usr/bin/env bash\n[ -e "%s/nobuild" ] && exit 1\necho "$2/built"\n' "$T" > "$T/bin/build"
chmod +x "$T/bin/apptainer" "$T/bin/entry" "$T/bin/build"

run() {  # run <profile lines>: one job in a fresh job dir; its output in $T/out, its exit code in $rc
    local jd; jd="$(mktemp -d "$T/job.XXXX")"
    mkdir -p "$jd/scripts/cluster/tools" && ln -s "$T/tree/resources" "$jd/resources"
    cp "$REPO/scripts/cluster/run_singularity.sh" "$jd/scripts/cluster/"
    echo "WANDB_API_KEY=k" > "$jd/scripts/cluster/.env.wandb"
    cat > "$jd/scripts/cluster/.env.cluster" <<EOF
CLUSTER_ISAAC_SIM_CACHE_DIR=$T/cache/docker-isaac-sim
CLUSTER_ISAACLAB_DIR=$T/remote
CLUSTER_SIF_PATH=$T/sif
REMOVE_CODE_COPY_AFTER_JOB=true
CLUSTER_PYTHON_EXECUTABLE="scripts/train.py"
OMP_NUM_THREADS=2
DOCKER_USER_HOME=$T/home
$1
EOF
    PATH="$T/bin:$PATH" TMPDIR="$T/tmp" SLURM_JOB_ID=7 \
        bash "$jd/scripts/cluster/run_singularity.sh" "$jd" hcrl-isaac "--task T" > "$T/out" 2>&1
    rc=$?
}
fails=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; sed 's/^/    /' "$T/out"; fails=$((fails + 1)); fi
}
has() { grep -qxF -- "$1" "$T/out"; }

code='print("a  b", $HOME)'
run "CLUSTER_CPU_ONLY=true
CLUSTER_JOB_COMMAND=$(printf '%q' "$(printf '%q ' python -c "$code")")"
check "a CPU-only job runs its command with the words as given" \
    '[ $rc -eq 0 ] && has "word [python]" && has "word [$code]"'
check "with no GPU, no driver libraries and no Vulkan setup" 'has "cuda []" && ! has --nv && ! grep -q icd.d "$T/out"'
check "without the Isaac Sim caches" '[ ! -e "$T/cache" ] && ! grep -q kit/cache "$T/out"'
check "with cafe_mpc's node build on PYTHONPATH" 'grep -q "^pythonpath /workspace/ext-builds/built" "$T/out"'
check "its artifacts dir and builds outlive the job" \
    'grep -qF "$T/remote/artifacts:/workspace/artifacts:rw" "$T/out" && [ -d "$T/remote/artifacts" ] && [ -d "$T/remote/ext-builds" ]'
check "and the node's scratch is cleaned" '[ -z "$(ls -A "$T/tmp")" ]'
touch "$T/nobuild"
run "CLUSTER_CPU_ONLY=true"
check "a failed build warns and runs the command without it" \
    '[ $rc -eq 0 ] && grep -q "cafe_mpc did not build" "$T/out" && has "pythonpath none" && has "word [scripts/train.py]"'

run ""
check "a GPU job runs the profile's script with its arguments" \
    '[ $rc -eq 0 ] && has "word [scripts/train.py]" && has "word [--task]" && has "word [T]"'
check "with the driver, the ICD and the caches" \
    'has --nv && grep -q nvidia_icd.json "$T/out" && grep -q kit/cache "$T/out" && [ -d "$T/cache/docker-isaac-sim/cache/ov" ]'
check "and no node build or masked card" 'has "cuda [unset]" && ! grep -q ext-builds "$T/out"'

[ "$fails" -eq 0 ] || exit 1
echo "all checks passed"
