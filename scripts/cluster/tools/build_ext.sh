#!/usr/bin/env bash
# Runs in the container of a CPU-only batch job: builds a staged package's C++ extension for this node, once per
# source, Python and CPU, and prints the directory to put on PYTHONPATH.
# Usage: build_ext.sh <package source dir> <cache dir>
set -euo pipefail
src="${1%/}" cache="$2"
name="$(basename "$src")"
py="${VIRTUAL_ENV:-/opt/isaaclab-venv}/bin/python"

# -march=native and linked to the image's Pinocchio: a build for another CPU type or image must never be reused
key="$({
    uname -m
    "$py" --version
    uv pip freeze -q --python "$py" | grep -E '^(pin|libpinocchio|cmeel.*)==' || true
    grep -m1 -E '^(flags|Features)[[:space:]]*:' /proc/cpuinfo || true
    cd "$src" && find . -type f -not -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
} | sha256sum | cut -c1-12)"
dest="${cache}/${name}-${key}"

# every file still there (a scratch purge takes single ones) and the extension loads
usable() {
    (cd "$1" && while IFS= read -r f; do [ -e "$f" ] || exit 1; done < .files) &&
        PYTHONPATH="$1:${PYTHONPATH:-}" "$py" -c "import ${name}._core" 2>&1
}

if [ -d "$dest" ] && usable "$dest" >/dev/null; then
    echo "[build_ext] using ${dest}" >&2
    echo "$dest"
    exit 0
fi
echo "[build_ext] building ${name} for this node's CPU into ${dest}" >&2
mkdir -p "$cache"
part="$(mktemp -d "${cache}/.partial.${name}.XXXXXX")"
work="$(mktemp -d)"
trap 'rm -rf "$part" "$work"' EXIT
cp -r "$src" "$work/"  # staged trees are never written
uv pip install -q --python "$py" --no-deps --target "$part" "$work/$name" >&2
# the extension finds Pinocchio at ../cmeel.prefix, which the image's venv holds
[ -e "$part/cmeel.prefix" ] || ln -s "$("$py" -c 'import cmeel, os; print(os.path.dirname(os.path.dirname(cmeel.__file__)))')/cmeel.prefix" "$part/"
(cd "$part" && find . -type f -not -name '.*' -not -path '*/__pycache__/*' > "$work/files" && mv "$work/files" .files)
usable "$part" >&2 || { echo "[build_ext] ${name} built but does not import" >&2; exit 1; }
chmod 755 "$part"
# two jobs may build at once: the first rename wins, and a build that no longer imports is moved out of the way
if [ -d "$dest" ] && ! usable "$dest" >/dev/null; then mv -T "$dest" "$work/stale" 2>/dev/null || true; fi
mv -T "$part" "$dest" 2>/dev/null || usable "$dest" >&2
echo "$dest"
