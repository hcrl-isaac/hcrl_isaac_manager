#!/usr/bin/env bash
# tools/build_ext.sh with a stub uv: one build per source, reused while it imports, rebuilt when it does not.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/venv/bin" "$T/site/cmeel" "$T/pkg_x"
printf '#!/usr/bin/env bash\nexec env PYTHONPATH="${PYTHONPATH:-}:%s" python3 "$@"\n' "$T/site" > "$T/venv/bin/python"
touch "$T/site/cmeel/__init__.py" "$T/pkg_x/a.cpp" "$T/builds"
echo pin==3.9.0 > "$T/image"
# `uv pip install ... --target DIR SRC`: a package whose _core imports, unless $T/broken
cat > "$T/bin/uv" <<EOF
#!/usr/bin/env bash
[ "\$2" = freeze ] && { cat "$T/image"; exit 0; }
while [ \$# -gt 0 ]; do [ "\$1" = --target ] && out="\$2"; shift; done
echo build >> "$T/builds"
mkdir -p "\$out/pkg_x" && touch "\$out/pkg_x/__init__.py" "\$out/pkg_x/data.xml"
[ -e "$T/broken" ] || touch "\$out/pkg_x/_core.py"
EOF
chmod +x "$T/bin/uv" "$T/venv/bin/python"
build() {
    PATH="$T/bin:$PATH" VIRTUAL_ENV="$T/venv" \
        bash "$REPO/scripts/cluster/tools/build_ext.sh" "$T/pkg_x" "$T/cache" 2> "$T/err"
}
builds() { wc -l < "$T/builds"; }
fails=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; cat "$T/err"; fails=$((fails + 1)); fi
}

one="$(build)"
check "the first job builds and prints only the directory" '[ -f "$one/pkg_x/_core.py" ] && [ -L "$one/cmeel.prefix" ]'
check "the next reuses it" '[ "$(build)" = "$one" ] && [ "$(builds)" -eq 1 ]'
rm -r "$one/pkg_x/_core.py" "$one/pkg_x/__pycache__"
check "a build that lost a file is rebuilt in place" \
    '[ "$(build)" = "$one" ] && [ "$(builds)" -eq 2 ] && [ -f "$one/pkg_x/_core.py" ]'
rm "$one/pkg_x/data.xml"
check "also when the lost file is not one the extension loads" \
    '[ "$(build)" = "$one" ] && [ "$(builds)" -eq 3 ] && [ -f "$one/pkg_x/data.xml" ]'
echo pin==4.0.0 > "$T/image"
check "an image with another Pinocchio gets its own build" '[ "$(build)" != "$one" ] && [ "$(builds)" -eq 4 ]'
echo change > "$T/pkg_x/a.cpp"
check "a changed source gets its own build" '[ "$(build)" != "$one" ] && [ "$(builds)" -eq 5 ]'
echo again > "$T/pkg_x/a.cpp"; touch "$T/broken"
check "a build that does not import fails" '! build > "$T/none" && [ ! -s "$T/none" ]'
check "and leaves nothing behind" '[ -z "$(ls -d "$T"/cache/.partial* 2>/dev/null)" ]'
[ "$fails" -eq 0 ] || exit 1
echo "all checks passed"
