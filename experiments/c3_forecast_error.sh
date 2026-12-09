#!/bin/bash
# Claim C3: how accurate the time-left forecast must be (report §7, Figure 7). EDF with give-up and backfill at load
# 0.9, fed perfect forecasts, synthetic forecasts with log-scale error sigma 0.3 - 1.6, the rollout forecaster, and
# the rollout forecaster recalibrated on Aug 16 - 22; plain EDF for reference.
source "$(dirname "$0")/common.sh"
need_data
M="My EDF (give-up + backfill)"
POLICIES="EDF + LRU;$M, perfect forecasts;$M, sigma 0.3;$M, sigma 0.6;$M, sigma 1;$M, sigma 1.6;$M;$M, recalibrated 1%;$M, recalibrated 0.5%"
echo "C3 forecast-error sweep -> $OUT/fi_sigma.jsonl ($(date +%T))"
sweep --schedulers "$POLICIES" --loads 0.9 --bursts 1 --out "$OUT/fi_sigma.jsonl"
echo "C3 done ($(date +%T)); summary: python experiments/compare.py $OUT"
