#!/bin/bash
# Claim C5: the oracle experiments of analysis/oracle_experiments/ (sensitivity, demotion ablation, follow-up, DAG
# replays, deadline sensitivity), every step of its README, in a new workspace under data/. Builds the inputs it needs
# first: the ten days Aug 23 - Sep 1 as plain DAY.json compact files, and the evaluation-day graphs. About 5 minutes.
source "$(dirname "$0")/common.sh"
ls data/freeinference/release/*/traces/*.jsonl.zst >/dev/null 2>&1 || { echo "run experiments/prepare_data.sh first" >&2; exit 1; }
IN=data/oracle-inputs; mkdir -p $IN/oracle-sensitivity/compact
for d in 2026-08-23 2026-08-24 2026-08-25 2026-08-26 2026-08-27 2026-08-28 2026-08-29 2026-08-30 2026-08-31 2026-09-01; do
  week=2026-08-23_2026-08-29; [[ $d > 2026-08-29 ]] && week=2026-08-30_2026-09-05     # Aug 29 from its own week
  out=$IN/oracle-sensitivity/compact/$d.json
  [[ -f $out ]] || "$PYTHON" -W ignore analysis/replay/extract.py data/freeinference/release/$week/traces/$d.jsonl.zst $out > /dev/null
done
[[ -d data/freeinference/milestone-preprocessed ]] ||
  "$PYTHON" -m prediction.predictor.preprocess_freeinference --output milestone-preprocessed     # ~1.5 min
ln -sfn "$PWD/data/freeinference/milestone-preprocessed" $IN/milestone-preprocessed
ln -sfn "$PWD/data/freeinference/release" $IN/release
W=$PWD/data/oracle-run-$(date +%Y%m%d-%H%M%S)
"$PYTHON" analysis/oracle_experiments/prepare_workspace.py "$W" --data "$PWD/$IN"
cd "$W"
for s in oracle-sensitivity/run_sensitivity.py oracle-sensitivity/summarize_sensitivity.py oracle-ablation/run_ablation.py \
         oracle-ablation/report_ablation.py oracle-ablation/policy-followup/run_followup.py \
         oracle-ablation/policy-followup/report_followup.py dag-replay/prepare.py dag-replay/replay.py dag-replay/report.py \
         dag-replay/all-turns/prepare.py dag-replay/all-turns/replay.py dag-replay/all-turns/report.py \
         dag-replay/all-turns/deadline-sensitivity/sweep.py dag-replay/all-turns/deadline-sensitivity/report.py; do
  echo "== $s"; "$PYTHON" "$s"
done
echo "results in $W; compare with analysis/oracle_experiments/FINDINGS.md"
