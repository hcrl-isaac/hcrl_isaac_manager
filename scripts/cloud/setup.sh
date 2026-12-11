#!/usr/bin/env bash
# Cloud profile: a CPU-test ilab venv over side-by-side clones, from Isaac Lab's lock via PyPI only (no Isaac Sim, as
# pypi.nvidia.com is unreachable there). Idempotent; scripts/cloud/pls runs it under a lock on the first call.
set -euo pipefail
cd "$(dirname "$0")/../.."
MANAGER=$PWD
PARENT=$(dirname "$MANAGER")
[ -f ilab/CLOUD ] && { echo "[cloud] ilab already built"; exit 0; }

mkdir -p resources
for repo in "$PARENT"/*/; do  # the sibling clones become resources/<repo>, as pls resolve would lay them out
    name=$(basename "$repo")
    [ "$repo" -ef "$MANAGER/" ] || [ -e "resources/$name" ] || ln -s "$repo" "resources/$name"
done
if [ ! -f resources/IsaacLab/uv.lock ]; then  # a clone cut short is replaced, not reused
    ref=$(sed -n 's/^\s*ref:\s*\([^ #]*\).*/\1/p' workspace.defaults.yaml | head -1)
    rm -rf resources/IsaacLab resources/IsaacLab.part
    git -c advice.detachedHead=false clone -q --depth 1 --branch "$ref" https://github.com/isaac-sim/IsaacLab.git resources/IsaacLab.part
    mv resources/IsaacLab.part resources/IsaacLab
fi
# pls test-scripts stages trees with rsync, which cloud images lack
command -v rsync > /dev/null || { apt-get install -y -qq rsync || { apt-get update -qq && apt-get install -y -qq rsync; }; } \
    > /dev/null 2>&1 || echo "[cloud] rsync install failed; pls test-scripts staging tests will fail"
[ -f workspace.yaml ] || printf 'isaaclab:\n  mode: source\n' > workspace.yaml

read -ra extras <<< "$(python3 scripts/resolve_workspace.py --isaaclab-extras)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
uv export --project resources/IsaacLab --frozen --no-hashes --no-emit-project --no-editable "${extras[@]}" -q > "$tmp/all.txt"
# the lock minus what only pypi.nvidia.com or the PyTorch index serves; torch then comes from PyPI at the lock's version
{ grep -vE '^(torch|torchvision|nvidia-|cuda-|isaacsim|\./|#|\s)' "$tmp/all.txt" || true; } > "$tmp/lock.txt"
{ grep -oE '^isaacsim[^=]*' "$tmp/all.txt" || true; } | sort -u > "$tmp/excludes.txt"
torch=$(grep -oE '^torch==[0-9.]+' "$tmp/all.txt")
vision=$(grep -oE '^torchvision==[0-9.]+' "$tmp/all.txt")

uv venv -q --allow-existing --relocatable --python 3.12 ilab
pip=(uv pip install -q --python ilab/bin/python)
"${pip[@]}" --no-deps -r "$tmp/lock.txt"
"${pip[@]}" "$torch" "$vision"  # PyPI's CUDA build, with its CUDA libs from PyPI; runs on CPU
"${pip[@]}" --no-deps $(for d in resources/IsaacLab/source/isaaclab*/; do echo "-e $d"; done)
"${pip[@]}" -e .
packages=()
for d in resources/hcrl_isaaclab resources/robot_rl resources/hcrl_sim2real resources/hcrl_vlm resources/*_tasks \
    resources/*_robots; do
    if [ -f "$d/pyproject.toml" ] || [ -f "$d/setup.py" ]; then packages+=(-e "$d"); fi
done
"${pip[@]}" --excludes "$tmp/excludes.txt" "${packages[@]}"
"${pip[@]}" -r scripts/docker/lock_overrides.txt
touch ilab/CLOUD
echo "[cloud] ilab built"
