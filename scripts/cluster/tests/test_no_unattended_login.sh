#!/usr/bin/env bash
# No ssh without a terminal may answer a cluster's 2FA prompt: every call is in BatchMode (a missing master fails, or
# opens with keys alone, instead of sending an empty code), and a compute-node hop goes over the master, never -J.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/scripts" "$T/remote/trees/default-0123456789/scripts/cluster/cluster_dev" "$T/.cluster_dev/zz"
touch "$T/remote/trees/default-0123456789/.complete"
printf '#!/usr/bin/env bash\ntrue\n' > "$T/remote/trees/default-0123456789/scripts/cluster/cluster_dev/node_exec.sh"
cp -r "$REPO/scripts/cluster" "$T/scripts/"
rm -rf "$T/scripts/cluster/config" && mkdir -p "$T/scripts/cluster/config/zz"
printf 'CLUSTER_ISAACLAB_DIR=%s\nCLUSTER_LOGIN=fake@host\nCLUSTER_SIF_PATH=/x\nCLUSTER_MIN_FREE_GB=0\n' "$T/remote" \
    > "$T/scripts/cluster/config/zz/.env.cluster"
printf '#!/usr/bin/env bash\n#SBATCH -p test\n' > "$T/scripts/cluster/config/zz/submit_job_slurm.sh"
# the fake ssh logs every call on one line; -O check answers from $T/up, and a master opens only with $T/keys
cat > "$T/bin/ssh" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$*" | tr '\n' ' ' >> "$T/calls"; echo >> "$T/calls"
for a in "\$@"; do [ "\$a" = "-O" ] && { [ -e "$T/up" ]; exit; }; done
[ "\$1" = -fN ] && { [ -e "$T/keys" ] && touch "$T/up"; exit; }
while [ \$# -gt 0 ]; do
    case "\$1" in
        -o|-J|-i|-p|-l|-F|-E|-c|-m|-L|-R|-D|-W|-b|-e|-S|-w|-Q|-B) shift 2 ;;
        -*) shift ;;
        *) shift; break ;;
    esac
done
exec bash -c "\$*"
EOF
printf '#!/usr/bin/env bash\necho "RUNNING n1"\n' > "$T/bin/squeue"
printf '#!/usr/bin/env bash\nexit 0\n' > "$T/bin/scancel"
printf '#!/usr/bin/env bash\nwhile [ $# -gt 0 ] && [ "$1" != bash ]; do shift; done\nexec "$@"\n' > "$T/bin/srun"
printf '#!/usr/bin/env bash\nexit 0\n' > "$T/bin/rsync"
chmod +x "$T/bin/"*
dev() { PATH="$T/bin:$PATH" HOME="$T" USER=me CLUSTER=zz bash "$T/scripts/cluster/cluster_dev/cluster_dev.sh" "$@"; }
ci() { PATH="$T/bin:$PATH" HOME="$T" CLUSTER=zz bash "$T/scripts/cluster/cluster_interface.sh" "$@"; }
# a logged call that could answer 2FA: one without BatchMode (-O control commands log in to nothing), or a -J hop
unattended() { grep -v -- ' -O ' "$T/calls" | grep -v 'BatchMode=yes'; grep -- ' -J ' "$T/calls"; }

fails=0
check() {
    if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fails=$((fails + 1)); fi
}

touch "$T/up"
printf 'JOBID=900\nNODE=n1\nJOB_STATE=RUNNING\nSSH_NODE_OK=yes\n' > "$T/.cluster_dev/zz/state"
CLUSTER_ATTACH_MODE=ssh dev exec -- true < /dev/null > "$T/out1" 2>&1
CLUSTER_ATTACH_MODE=ssh dev exec --detach --log "$T/run.log" -- true < /dev/null >> "$T/out1" 2>&1
ci list < /dev/null >> "$T/out1" 2>&1
check "with the master up, every call is in BatchMode and no hop uses -J" "! unattended | grep -q ."
check "the node hop goes through the master" "grep -q 'ProxyCommand=ssh .*ControlPath=$T/.ssh/cm/%%C.*BatchMode=yes -W %h:%p fake@host' '$T/calls'"

rm -f "$T/up" "$T/calls"
dev kill --all < /dev/null > "$T/out2" 2>&1; rc=$?
check "kill with the master down and no terminal stops without a 2FA answer" \
    "[ $rc != 0 ] && ! unattended | grep -q . && grep -q 'pls connect --on zz' '$T/out2'"
rm -f "$T/calls"
ci stop 7 < /dev/null > "$T/out3" 2>&1; rc=$?
check "a jobs verb with the master down and no terminal stops without a 2FA answer" \
    "[ $rc != 0 ] && ! unattended | grep -q . && grep -q 'pls connect --on zz' '$T/out3'"
rm -f "$T/calls"; touch "$T/keys"
ci stop 7 < /dev/null > "$T/out4" 2>&1; rc=$?
check "where keys alone log in, a jobs verb with no terminal opens the master and runs" \
    "[ $rc = 0 ] && [ -e '$T/up' ] && ! unattended | grep -q ."

if [ "$fails" -ne 0 ]; then
    for f in "$T"/out* "$T/calls"; do echo "--- $f"; tail -12 "$f" 2>/dev/null; done
    exit 1
fi
echo "all checks passed"
