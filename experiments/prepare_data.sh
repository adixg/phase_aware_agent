#!/bin/bash
# Download the FreeInference trace (Hugging Face, pinned revision, about 1.7 GB) and reduce the days the experiments
# use to the simulator's compact format: the policies' history days (May 17 - Jul 11) and the test days (Aug 23 -
# Sep 1). Also unpacks the rollout forecaster's output for the test days. About 10 - 20 minutes; idempotent.
source "$(dirname "$0")/common.sh"
if ! ls data/freeinference/release/*/traces/*.jsonl.zst >/dev/null 2>&1; then
  "$PYTHON" -c "from huggingface_hub import snapshot_download as d; d('harvardMadsys/freeinference_agentic_trace', repo_type='dataset', revision='bb26cf72c9c20f2b05f765d88548156a74d3c253', local_dir='data/freeinference', allow_patterns=['release/*/manifest.json','release/*/traces/*'])"
fi
mkdir -p data/freeinference/compact
wanted=$("$PYTHON" -c "from analysis.replay.run_gate import TRAIN_DAYS; print(' '.join(TRAIN_DAYS))")
wanted="$wanted ${TEST_DAYS//,/ }"
for f in data/freeinference/release/*/traces/*.jsonl.zst; do
  day=$(basename "$f" .jsonl.zst); week=$(basename "$(dirname "$(dirname "$f")")")
  [[ " $wanted " == *" $day "* ]] || continue
  out=data/freeinference/compact/${week}__${day}.json      # a day at a week boundary is in both weeks' releases
  [[ -f $out ]] || { echo "extract $week $day"; "$PYTHON" -W ignore analysis/replay/extract.py "$f" "$out" > /dev/null; }
done
mkdir -p "$(dirname "$ROLLOUT")"
[[ -f $ROLLOUT ]] || "$PYTHON" -c "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(open(sys.argv[1], 'rb'), open(sys.argv[2], 'wb'))" \
  results/forecasts/rollout_2026-08-23_2026-09-01.jsonl.zst "$ROLLOUT"
echo "data ready: $(ls data/freeinference/compact | wc -l) compact days, $ROLLOUT"
