#!/bin/bash
# Run a command under a memory guard for the whole job, workers included (ulimit -v only limits each process).
# Kills the job's process group if its total resident memory passes BUDGET_GB, or the machine's available memory
# falls below FLOOR_GB. Polls 5 times a second; prints the peak at the end. Defaults 4 GB / 6 GB: WSL can die before its
# own MemAvailable looks low when Windows is short of RAM, so the floor is generous and heavy jobs go to PACE.
#
#   BUDGET_GB=4 FLOOR_GB=6 scripts/memguard.sh python -m analysis.replay.burst_eval ...
set -u
for v in "${BUDGET_GB:-4}" "${FLOOR_GB:-6}"; do       # whole GB only: a bad value must stop here, not disable the guard
    [[ $v =~ ^[0-9]+$ ]] || { echo "memguard: BUDGET_GB and FLOOR_GB must be whole numbers of GB (got '$v')" >&2; exit 2; }
done
BUDGET_KB=$(( ${BUDGET_GB:-4} * 1024 * 1024 ))
FLOOR_KB=$(( ${FLOOR_GB:-6} * 1024 * 1024 ))
setsid "$@" &
PID=$!
# The job is in its own session once setsid has run, and only then: until its session id is its own pid, it is still
# in ours, and measuring "our" session would watch the wrong processes for the whole run.
for _ in $(seq 500); do
    [[ "$(ps -o sid= "$PID" 2>/dev/null | tr -d ' ')" == "$PID" ]] && break
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.01
done
PGID=$PID
if kill -0 "$PID" 2>/dev/null && [[ "$(ps -o sid= "$PID" | tr -d ' ')" != "$PID" ]]; then
    echo "memguard: could not put the job in its own session; stopping it rather than running it unguarded" >&2
    kill -TERM "$PID"; exit 2
fi
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
    USED=$(ps -o rss= --sid "$PGID" 2>/dev/null | awk '{s+=$1} END {print s+0}')   # setsid: session id = pid
    AVAIL=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    (( USED > PEAK )) && PEAK=$USED
    if (( USED > BUDGET_KB || AVAIL < FLOOR_KB )); then
        echo "memguard: killed (job ${USED} KB, available ${AVAIL} KB; budget ${BUDGET_KB}, floor ${FLOOR_KB})" >&2
        kill -TERM -- "-$PGID" 2>/dev/null; sleep 2; kill -KILL -- "-$PGID" 2>/dev/null
        wait "$PID" 2>/dev/null
        exit 137
    fi
    sleep 0.2
done
wait "$PID"
CODE=$?
echo "memguard: peak $(( PEAK / 1024 )) MB" >&2
exit $CODE
