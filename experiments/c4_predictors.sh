#!/bin/bash
# Claim C4: the predictor gates of Table 4 (report §5.3), from the trace, under the pre-registered protocol of
# analysis/dag/README.md: each predictor is tuned on Aug 9 - 15 (fit May 17 - Aug 8), then refitted on May 17 - Aug 15
# and scored once on the validation week Aug 16 - 22. --validate refuses a second read in the same checkout (it
# leaves a marker under data/freeinference/); a fresh clone can run it once. About 20 minutes; the duration tuning
# peaks near 8.5 GB of RAM and the combined forecast near 12 - 13 GB.
source "$(dirname "$0")/common.sh"
ls data/freeinference/release/*/traces/*.jsonl.zst >/dev/null 2>&1 || { echo "run experiments/prepare_data.sh first" >&2; exit 1; }
if [[ ! -f data/freeinference/dag_all/session_rows.csv.gz ]]; then
  "$PYTHON" -m analysis.dag.build --week all --out data/freeinference/dag_all        # ~1.5 min
  "$PYTHON" -m analysis.dag.online data/freeinference/dag_all                        # 2,171,252 request events
  "$PYTHON" -m analysis.dag.session data/freeinference/dag_all                       # 77,955 user turns
fi
for pair in tool_eval_16w:tools16w duration_eval_16w:duration16w session_eval_16w:session16w; do   # P1, P2, P3
  module=${pair%%:*} folder=${pair##*:}
  [[ -f data/freeinference/$folder/frozen.json ]] || "$PYTHON" -m analysis.dag.$module --tune
  "$PYTHON" -m analysis.dag.$module --validate
done
# The combined forecast (Table 4's last row) peaks at about 12 - 13 GB with one worker: run it only with room to spare.
avail_gb=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
if (( avail_gb >= 14 )); then
  "$PYTHON" -m analysis.dag.combined_eval --week validation --workers 1          # ~4 min
else
  echo "skipping the combined forecast: it needs about 13 GB free, $avail_gb GB available" >&2
fi
"$PYTHON" -m prediction.compare.run --leaderboard        # Tables 6 and 7, from the validated results in prediction/compare/results
