#!/usr/bin/env bash
# scripts/larg/train.sh through an ssh stub against a fake box: the flat layout's train.py under the workspace's
# ilab python, torchrun only for several GPUs, argv quoting, the GPU pin, and per-run/per-GPU scratch dirs.
set -u
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/ws/ilab/bin" "$T/ws/scripts" "$T/ws/resources/hcrl_isaaclab/scripts"
# a copy of the scripts outside any git checkout, so the ssh pools are this test's own compute.local.toml
REPO="$T/repo"
mkdir -p "$REPO/scripts/cluster"
cp -r "$SRC/scripts/larg" "$REPO/scripts/"
cp -r "$SRC/scripts/cluster/res" "$REPO/scripts/cluster/"
cat > "$REPO/scripts/cluster/res/compute.local.toml" <<'EOF'
[compute.a100]
kind = "ssh"
hosts = ["hazard"]
domain = "example.org"
user = "tester"

[compute.a40]
kind = "ssh"
hosts = ["pogba"]
domain = "example.org"
user = "tester"
render = true
EOF
REAL_PY="$(command -v python3)"
cat > "$T/bin/ssh" <<'EOF'
#!/usr/bin/env bash
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-J|-i|-p|-l|-F) shift 2 ;;
        -*) shift ;;
        *) shift; break ;;
    esac
done
exec bash -c "$*"
EOF
# the box's python records what it was asked to run and the environment it got
cat > "$T/ws/ilab/bin/python" <<EOF
#!/usr/bin/env bash
{ printf 'ARG<%s>\n' "\$@"; echo "CVD=\${CUDA_VISIBLE_DEVICES:-unset}"; echo "TMPDIR=\$TMPDIR"; echo "OMNI=\$OMNI_CACHE_DIR"
  echo "PWD=\$PWD"; echo "PP=\${PYTHONPATH:-}"; echo "INUSE=\$(ls "\$PWD/.in-use" 2>/dev/null | tr '\n' ' ')"
  echo "SELF=\$\$"; } > "$T/ran"
# a long run (the "long" flag): on TERM it notes whether its tree is still marked, then takes a moment to exit
if [ -f "$T/long" ]; then
    trap 'echo "TERMED inuse=\$(ls "\$PWD/.in-use" 2>/dev/null | tr "\n" " ")" >> "$T/ran"; sleep 0.5; exit 143' TERM
    sleep 30 & wait
fi
EOF
chmod +x "$T/bin/ssh" "$T/ws/ilab/bin/python"
launch() { env PATH="$T/bin:$PATH" LARG_REMOTE_DIR="$T/ws" LARG_SCRATCH="$T/scratch" "$@"; }

fails=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi
}
wait_ran() { for _ in $(seq 50); do [ -s "$T/ran" ] && return; sleep 0.1; done; }

rm -f "$T/ran"
launch CUDA_VISIBLE_DEVICES=2 bash "$REPO/scripts/larg/train.sh" pogba fb_explore/T1-CubeLift-v0 "rate 0.5 seed 1" "cube lift" 4096 \
    -- --rate 0.5 --headless > "$T/out1" 2>&1
wait_ran
check "one GPU runs the flat layout's train.py directly" "grep -qx 'ARG<resources/hcrl_isaaclab/scripts/train.py>' '$T/ran' && ! grep -q 'torch.distributed' '$T/ran'"
check "run name and group keep their spaces" "grep -qx 'ARG<rate 0.5 seed 1>' '$T/ran' && grep -qx 'ARG<cube lift>' '$T/ran'"
check "extra args and num_envs pass through" "grep -qx 'ARG<--headless>' '$T/ran' && grep -qx 'ARG<4096>' '$T/ran' && grep -qx 'ARG<--video>' '$T/ran'"
check "the GPU pin is exported" "grep -qx 'CVD=2' '$T/ran'"
check "TMPDIR and, unleased, the Kit cache are per run, on scratch" \
    "grep -q '^TMPDIR=$T/scratch/larg-runs/fb_explore_T1-CubeLift-v0_.*_gpu2/tmp$' '$T/ran' && grep -q '^OMNI=$T/scratch/larg-runs/fb_explore_T1-CubeLift-v0_.*_gpu2/kit-cache/omni$' '$T/ran'"
check "the log lands in the run dir" "grep -q 'log: $T/scratch/larg-runs/.*_gpu2/train.log' '$T/out1'"

rm -f "$T/ran"
launch LARG_NPROC=2 CUDA_VISIBLE_DEVICES=0,1 bash "$REPO/scripts/larg/train.sh" pogba fb_explore/T1-CubeLift-v0 r > "$T/out2" 2>&1
wait_ran
check "several GPUs run under torchrun with --distributed" \
    "grep -qx 'ARG<torch.distributed.run>' '$T/ran' && grep -qx 'ARG<--nproc_per_node=2>' '$T/ran' && grep -qx 'ARG<--distributed>' '$T/ran'"

check "a host of a render pool records video in-process" "sed -n '/^ARG<--video>$/{n;p}' '$T/ran' | grep -qx 'ARG<on>'"
check "an unleased launch says so" "grep -q 'LARG_HOLDER unset' '$T/out2'"

rm -f "$T/ran"
launch CUDA_VISIBLE_DEVICES=3 bash "$REPO/scripts/larg/train.sh" hazard fb_explore/T1-CubeLift-v0 r > "$T/out3" 2>&1
wait_ran
check "a host of a pool without render passes --video async" "sed -n '/^ARG<--video>$/{n;p}' '$T/ran' | grep -qx 'ARG<async>'"
check "a short host name reaches its pool's login and domain" \
    "[ \"\$(source '$REPO/scripts/larg/common.sh'; larg_target hazard)\" = tester@hazard.example.org ]"
check "the default remote paths use the pools' login" \
    "[ \"\$(source '$REPO/scripts/larg/common.sh'; echo \$LARG_REMOTE_DIR \$(larg_scratch))\" = '/var/local/tester/hcrl_isaac_manager /var/local/tester' ]"
check "a run without a tree reports python's own pid" "grep -qx \"SELF=\$(sed -n 's/^started pid //p' '$T/out3')\" '$T/ran'"

# `--` right after run_group: num_envs is omitted, not the separator
rm -f "$T/ran"
launch CUDA_VISIBLE_DEVICES=3 bash "$REPO/scripts/larg/train.sh" hazard fb_explore/T1-Kick-v0 r grp -- --seed 7 > "$T/out9" 2>&1
wait_ran
check "an omitted num_envs never takes the -- separator" \
    "! grep -qx 'ARG<--num_envs>' '$T/ran' && ! grep -qx 'ARG<-->' '$T/ran' && grep -qx 'ARG<--seed>' '$T/ran' && grep -qx 'ARG<grp>' '$T/ran'"
rm -f "$T/ran"
launch bash "$REPO/scripts/larg/train.sh" hazard fb_explore/T1-Kick-v0 r grp lots > "$T/out10" 2>&1
sleep 1
check "a num_envs that is not a number launches nothing" "[ ! -e '$T/ran' ] && grep -q 'num_envs must be a number' '$T/out10'"

# LARG_HOLDER leases the pinned cards through `pls res claim` first; a refused claim launches nothing
cat > "$T/bin/python3" <<EOF
#!/usr/bin/env bash
case "\$1" in *res.py) shift; echo "\$@" > "$T/claimed"; exit "\${CLAIM_RC:-0}" ;; esac
exec "$REAL_PY" "\$@"
EOF
chmod +x "$T/bin/python3"
rm -f "$T/ran"
launch LARG_HOLDER=me CUDA_VISIBLE_DEVICES=0,2 bash "$REPO/scripts/larg/train.sh" pogba fb_explore/T1-CubeLift-v0 r > "$T/out4" 2>&1
wait_ran
check "LARG_HOLDER claims every pinned card" "grep -q 'claim pogba:0 pogba:2 --holder me --note r' '$T/claimed'"
check "a leased run shares its cards' Kit cache" "grep -qx 'OMNI=$T/scratch/kit-cache/gpu0,2/omni' '$T/ran'"
rm -f "$T/ran"
launch CLAIM_RC=1 LARG_HOLDER=me CUDA_VISIBLE_DEVICES=1 bash "$REPO/scripts/larg/train.sh" pogba fb_explore/T1-CubeLift-v0 r > "$T/out5" 2>&1
sleep 1
check "a refused claim launches nothing" "[ ! -e '$T/ran' ]"

# --tree: a staged tree's own repos first on PYTHONPATH, run from the tree, marked in use while it lasts
TR="$T/ws/trees/kick-0123456789"
mkdir -p "$TR/resources/hcrl_isaaclab/scripts" "$TR/resources/fb_explore_tasks" "$T/ws/resources/robot_rl"
touch "$TR/.complete" "$TR/resources/hcrl_isaaclab/setup.py" "$TR/resources/fb_explore_tasks/pyproject.toml" "$T/ws/resources/robot_rl/setup.py"
ln -s "$T/ws/resources/robot_rl" "$TR/resources/robot_rl"
mkdir -p "$T/ws/trees/kick-9999999999.partial.1"
rm -f "$T/ran"
touch -d '30 days ago' "$TR"  # staged long ago: launching from it is a use the tree prune must see
launch CUDA_VISIBLE_DEVICES=0 bash "$REPO/scripts/larg/train.sh" --tree kick hazard fb_explore/T1-Kick-v0 r > "$T/out6" 2>&1
check "a launch from a tree refreshes its mtime" "[ -n \"\$(find '$TR' -maxdepth 0 -mtime -1)\" ]"
wait_ran
check "a tree run starts in the newest complete tree" "grep -qx 'PWD=$TR' '$T/ran'"
check "the tree's staged repos lead PYTHONPATH, linked ones are left to the venv" \
    "grep -q '^PP=.*$TR/resources/hcrl_isaaclab' '$T/ran' && grep -q '^PP=.*$TR/resources/fb_explore_tasks' '$T/ran' && ! grep -q '^PP=.*robot_rl' '$T/ran'"
check "the tree is marked in use while the run lasts" "grep -q '^INUSE=larg\.[0-9]' '$T/ran'"
for _ in $(seq 30); do [ -z "$(ls "$TR/.in-use" 2>/dev/null)" ] && break; sleep 0.1; done
check "and unmarked when it ends" "[ -z \"\$(ls '$TR/.in-use' 2>/dev/null)\" ]"
# stopping a tree run by its reported pid ends python, and the tree stays marked until python has exited
rm -f "$T/ran"; touch "$T/long"
launch CUDA_VISIBLE_DEVICES=0 bash "$REPO/scripts/larg/train.sh" --tree kick hazard fb_explore/T1-Kick-v0 r > "$T/out8" 2>&1
wait_ran
pid="$(sed -n 's/^started pid //p' "$T/out8")"
check "a tree run prints a group stop line" "grep -qx \"stop: kill -- -$pid\" '$T/out8'"
check "while it runs, the tree is marked" "[ -n \"\$(ls '$TR/.in-use' 2>/dev/null)\" ]"
kill -TERM "$pid"
for _ in $(seq 100); do [ -z "$(ls "$TR/.in-use" 2>/dev/null)" ] && ! kill -0 "$pid" 2>/dev/null && break; sleep 0.1; done
check "TERM to the reported pid reaches python" "grep -q '^TERMED' '$T/ran'"
check "which still finds the tree marked while it exits" "grep -q '^TERMED inuse=larg\.$pid' '$T/ran'"
check "and the mark goes once python has exited" "[ -z \"\$(ls '$TR/.in-use' 2>/dev/null)\" ] && ! kill -0 '$pid' 2>/dev/null"
rm -f "$T/long"

rm -f "$T/ran"
launch bash "$REPO/scripts/larg/train.sh" --tree nosuch hazard fb_explore/T1-Kick-v0 r > "$T/out7" 2>&1
sleep 1
check "an unknown tree launches nothing and says so" "[ ! -e '$T/ran' ] && grep -q 'no staged tree nosuch' '$T/out7'"

if [ "$fails" -ne 0 ]; then
    for f in "$T"/out* "$T/ran"; do echo "--- $f"; cat "$f" 2>/dev/null | tail -20; done
    exit 1
fi
echo "all checks passed"
