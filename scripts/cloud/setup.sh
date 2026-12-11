#!/usr/bin/env bash
# Cloud profile: build a CPU-test ilab venv in a claude.ai cloud container, where the workspace repos are cloned side
# by side and pypi.nvidia.com is unreachable. Run from the dir holding the clones; idempotent; logs to ilab/cloud.log.
# Isaac Lab's lock is installed from PyPI (CUDA torch from PyPI, no Isaac Sim): enough for `pls test`, not for sims.
set -euo pipefail
cd "$(dirname "$0")/../.."
MANAGER=$PWD
PARENT=$(dirname "$MANAGER")
[ -f "$MANAGER/ilab/CLOUD" ] && { echo "[cloud] ilab already built"; exit 0; }

mkdir -p resources
for repo in "$PARENT"/*/; do  # the sibling clones become resources/<repo>, as pls resolve would lay them out
    name=$(basename "$repo")
    [ "$repo" -ef "$MANAGER/" ] || [ -e "resources/$name" ] || ln -s "$repo" "resources/$name"
done
ref=$(sed -n 's/^\s*ref:\s*\([^ #]*\).*/\1/p' workspace.defaults.yaml | head -1)
[ -d resources/IsaacLab ] || git clone -q --depth 1 --branch "$ref" https://github.com/isaac-sim/IsaacLab.git resources/IsaacLab
[ -f workspace.yaml ] || printf 'isaaclab:\n  mode: source\n' > workspace.yaml

extras=$(python3 scripts/resolve_workspace.py --isaaclab-extras 2>/dev/null || echo "--extra rsl-rl --extra ovphysx --extra importers --extra video")
tmp=$(mktemp -d)
# the lock minus what only pypi.nvidia.com or the PyTorch index serves (Isaac Sim; torch comes from PyPI below)
uv export --project resources/IsaacLab --frozen --no-hashes --no-emit-project --no-editable $extras -q \
    | grep -vE '^(torch|torchvision|nvidia-|cuda-|isaacsim|\./|#|\s)' | sed 's/ ;.*//' | grep -v '^$' > "$tmp/lock.txt"
grep -oE '^isaacsim[^=]*' <(uv export --project resources/IsaacLab --frozen --no-hashes $extras -q) | sort -u > "$tmp/excludes.txt"

uv venv -q --allow-existing --relocatable --python 3.12 ilab
pip=(uv pip install -q --python ilab/bin/python)
"${pip[@]}" --no-deps -r "$tmp/lock.txt"
"${pip[@]}" torch==2.11.0 torchvision==0.26.0  # PyPI's CUDA build with its CUDA libs from PyPI; runs on CPU
"${pip[@]}" --no-deps $(for d in resources/IsaacLab/source/isaaclab*/; do echo "-e $d"; done)
"${pip[@]}" -e .
packages=()
for d in resources/hcrl_isaaclab resources/robot_rl resources/hcrl_sim2real resources/hcrl_vlm resources/*_tasks resources/*_robots; do
    [ -f "$d/pyproject.toml" ] || [ -f "$d/setup.py" ] && packages+=(-e "$d")
done
"${pip[@]}" --excludes "$tmp/excludes.txt" "${packages[@]}"
"${pip[@]}" -r scripts/docker/lock_overrides.txt
rm -rf "$tmp"
touch ilab/CLOUD
echo "[cloud] ilab built"
