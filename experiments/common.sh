# Shared settings for the experiment scripts (sourced, not run).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}
# Each worker holds a few days of sessions: about 1 GB each at full scale. Default: up to 8, two fewer than the cores.
WORKERS=${WORKERS:-$(( $(nproc) > 10 ? 8 : ( $(nproc) > 3 ? $(nproc) - 2 : 1 ) ))}
OUT=${OUT:-results/rerun}
TEST_DAYS=2026-08-23,2026-08-24,2026-08-25,2026-08-26,2026-08-27,2026-08-28,2026-08-29,2026-08-30,2026-08-31,2026-09-01
if [[ "${QUICK:-0}" == 1 ]]; then           # two days and three loads: a few minutes, same code path
  TEST_DAYS=2026-08-26,2026-08-27
  OUT=${OUT%/}_quick
fi
ROLLOUT=data/herfc/rollout.jsonl
# The report's setting: L40S step engine, its real 458K-token KV pool (sessions with larger prompts cannot run and
# are dropped), 8 requests at once, deadline 4x each session's own time, with and without a 3.2x CPU tier.
COMMON=(--engine steps --slots 8 --load-basis mean --window 3600 --kv 457824 --max-prompt 457824 --scales 4
        --tiers "recompute;CPU tier 3.2x, shared link" --workers "$WORKERS" --days "$TEST_DAYS" --pred-table "$ROLLOUT")
sweep() { "$PYTHON" -m analysis.replay.burst_eval "${COMMON[@]}" "$@"; }
need_data() {
  ls data/freeinference/compact/*__2026-08-23.json >/dev/null 2>&1 && [[ -f $ROLLOUT ]] ||
    { echo "missing data: run experiments/prepare_data.sh first" >&2; exit 1; }
}
mkdir -p "$OUT"
