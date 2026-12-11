#!/usr/bin/env bash
# trees.sh's data push through an ssh stub: new committed data files reach the cluster's shared copy, while a Git LFS
# pointer, an uncommitted file, a local symlink and the data repo's worktrees never ship.
set -euo pipefail  # as cluster_dev.sh runs: a helper's stray non-zero status must not end the push
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin"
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
chmod +x "$T/bin/ssh"
export PATH="$T/bin:$PATH"

L="$T/local/resources/motion_datasets"
R="$T/cluster/resources/motion_datasets"
mkdir -p "$L/ibfm" "$L/amass" "$L/worktrees/x" "$R/amass"
head -c 5000 /dev/urandom > "$L/ibfm/new.pt"
echo '{}' > "$L/ibfm/new.manifest.json"
printf 'version https://git-lfs.github.com/spec/v1\noid sha256:%064d\nsize 20\n' 0 > "$L/amass/big.pt"
head -c 3000 /dev/urandom > "$L/worktrees/x/wt.pt"
echo notes > "$L/README.md"
echo '{}' > "$L/zz_last_small.manifest.json"  # the last small file found is not a pointer
head -c 4000 /dev/urandom > "$R/amass/big.pt"
cp "$R/amass/big.pt" "$T/big.orig"
mkdir -p "$R/lafan1" "$L/lafan1" "$T/cluster_target"
ln -s "$T/only_here/t2.pt" "$L/lafan1/t2.pt"  # a link to a path the cluster lacks
ln -s "$T/cluster_target/t2.pt" "$R/lafan1/t2.pt"
git -C "$L" init -q && git -C "$L" add -A && git -C "$L" -c user.name=t -c user.email=t@t commit -qm data
head -c 2000 /dev/urandom > "$L/lafan1/scratch.pt"  # not committed

log() { :; }
err() { echo "$*" >&2; }
LOCAL_ISAACLAB_DIR="$T/local" REMOTE_ISAACLAB_DIR="$T/cluster" CLUSTER_LOGIN=login SSH_OPTS=()
# shellcheck source=/dev/null
source "$REPO/scripts/cluster/cluster_dev/trees.sh"

fails=0
check() {
    if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi
    return 0
}
pointers="$(_lfs_pointers "$L")"  # unguarded: a non-zero status here ends this test under set -e
check "only the LFS pointer is listed" '[ "$pointers" = "/amass/big.pt" ]'
pushed=0
_push_data > /dev/null 2>&1 && pushed=1
check "the push succeeds" '[ "$pushed" -eq 1 ]'
check "a new data file ships" 'cmp -s "$L/ibfm/new.pt" "$R/ibfm/new.pt"'
check "its manifest ships" '[ -f "$R/ibfm/new.manifest.json" ]'
check "an LFS pointer leaves the real file alone" 'cmp -s "$T/big.orig" "$R/amass/big.pt"'
check "worktrees never ship" '[ ! -e "$R/worktrees" ]'
check "non-data files never ship" '[ ! -e "$R/README.md" ]'
check "an uncommitted data file never ships" '[ ! -e "$R/lafan1/scratch.pt" ]'
check "a local symlink leaves the cluster's alone" '[ "$(readlink "$R/lafan1/t2.pt")" = "$T/cluster_target/t2.pt" ]'
[ "$fails" -eq 0 ]
