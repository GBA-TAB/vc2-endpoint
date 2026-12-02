#!/bin/bash
# play.sh <build dir> <file.vc2> [vc2play options]: desktop off, play, desktop back on (run as root on the board)
# VC2_GOVERNOR=performance VC2_POLICIES="policy4 policy6": those cpufreq policies at that governor during the
# play, the old governors restored after (RK3588: policy0 = A55 0-3, policy4 = A76 4-5, policy6 = A76 6-7).
build=$1; clip=$2; shift 2
declare -A old
if [ -n "${VC2_GOVERNOR:-}" ]; then
    for p in ${VC2_POLICIES:-policy4}; do
        f=/sys/devices/system/cpu/cpufreq/$p/scaling_governor
        [ -w "$f" ] || { echo "play.sh: $f not writable" >&2; exit 1; }
        old[$p]=$(cat "$f"); echo "$VC2_GOVERNOR" > "$f"
    done
fi
systemctl stop lightdm; sleep 2
"$build/vc2play" "$@" "$clip"
rc=$?
systemctl start lightdm
for p in "${!old[@]}"; do echo "${old[$p]}" > /sys/devices/system/cpu/cpufreq/$p/scaling_governor; done
exit $rc
