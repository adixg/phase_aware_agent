#!/bin/bash
# Claim C1: deadline order against the prior schedulers as offered load grows (report §6.4: the load curves and the
# goodput figure). Every policy at offered loads 0.3 - 1.3, with and without a CPU tier, on Aug 23 - Sep 1; then the
# burstiness sweep at load 0.9, the sessions/hour of each load and the inter-arrival CV of each burst level.
# QUICK=1: two days, three loads, no burstiness sweep.
source "$(dirname "$0")/common.sh"
need_data
POLICIES="FCFS + LRU (vLLM);Continuum (TTL pins);CacheWise;SRPT (history estimates);LLF (history estimates);LAS (Autellix-style);EDF + LRU;My EDF (give-up + backfill);My EDF (give-up + backfill), perfect forecasts"
LOADS=0.3,0.5,0.7,0.9,1.1,1.3
[[ "${QUICK:-0}" == 1 ]] && LOADS=0.5,0.9,1.3
echo "C1 load sweep -> $OUT/fi_load.jsonl ($(date +%T))"
sweep --schedulers "$POLICIES" --loads $LOADS --bursts 1 --out "$OUT/fi_load.jsonl"
if [[ "${QUICK:-0}" != 1 ]]; then
  echo "C1 burstiness sweep -> $OUT/fi_burst.jsonl ($(date +%T))"
  sweep --schedulers "$POLICIES" --loads 0.9 --bursts 1,2,4,8,16 --out "$OUT/fi_burst.jsonl"
  "$PYTHON" experiments/arrival_cv.py --days "$TEST_DAYS" --out "$OUT/cv.json"
fi
"$PYTHON" experiments/rates.py --days "$TEST_DAYS" --loads $LOADS --out "$OUT/rates.json"
echo "C1 done ($(date +%T)); figures: python scripts/final_slides.py --results $OUT --out figures/$(basename "$OUT")"
