#!/usr/bin/env bash
# Run every manager script test: scripts/<area>/tests/test_*.py (unittest) and test_*.sh (bash). Tests use stubs
# only (no cluster, ssh, Ray or GPU). Fails if any test fails or if none is found.
set -u
cd "$(dirname "$0")/.."

# every test's temp files, and its subprocesses', land in this run's own dir, removed however the run ends
run_tmp=$(mktemp -d "${TMPDIR:-/tmp}/run_tests.XXXXXX") || exit 1
trap 'rm -rf "$run_tmp"' EXIT
export TMPDIR="$run_tmp"
# a suite stays near 4 cores and yields to sims sharing the box (hcrl2's deploy-sims stall under a full-box suite)
for var in OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export "$var=${!var:-4}"
done
renice -n 10 $$ > /dev/null 2>&1 || true

failed=() found=0
while IFS= read -r dir; do
    if compgen -G "$dir/test_*.py" > /dev/null; then
        found=$((found + 1))
        echo "== python: $dir"
        python3 -m unittest discover -s "$dir" -p 'test_*.py' || failed+=("$dir (python)")
    fi
    for test in "$dir"/test_*.sh; do
        [ -f "$test" ] || continue
        found=$((found + 1))
        echo "== shell: $test"
        bash "$test" || failed+=("$test")
    done
done < <(find scripts -type d -name tests -not -path '*/__pycache__/*' | sort)

if [ "$found" -eq 0 ]; then
    echo "[run_tests] no tests found under scripts/*/tests" >&2
    exit 1
fi
if [ "${#failed[@]}" -gt 0 ]; then
    printf '[run_tests] FAILED: %s\n' "${failed[@]}" >&2
    exit 1
fi
echo "[run_tests] all $found test group(s) passed"
