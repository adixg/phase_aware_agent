#!/bin/bash
# The three step-profile runs the replay's step engine needs (submit from the repo root on a PACE login node):
#   1. H200, 32K: the same as job 7408425, now also recording the server's own prefill time (GPU vs off-GPU)
#   2. L40S, 32K: the GPU of the earlier pressure runs (scripts/pressure_replay.sbatch), to check the engine there
#   3. H200, 128K: prompts and contexts up to 120K, so agent-length prompts are measured, not extrapolated from 30K
# Each ~20-40 min. Results: results/traces/stepprof-<jobid>-<tag>/. Fit each with scripts/step_fit.py.
set -euo pipefail
LONG_ARGS=(--prompts 1024,8192,32768,65536,120000 --contexts 4096,32768,65536,120000 --batches 1,2,4,8
           --mixed-batches 1,4,8 --mixed-decode-tokens 4096 --max-kv-tokens 1500000)
TAG=h200 sbatch --time=00:45:00 -C H200 scripts/step_profile.sbatch
TAG=l40s sbatch --time=00:45:00 -C L40S scripts/step_profile.sbatch
TAG=h200-128k MAX_MODEL_LEN=131072 sbatch --time=01:30:00 -C H200 scripts/step_profile.sbatch "${LONG_ARGS[@]}"
# the L40S at 128K (its 458K pool holds up to ~3 decoding 120K-context requests): the replay's validated GPU
TAG=l40s-128k MAX_MODEL_LEN=131072 sbatch --time=01:30:00 -C L40S scripts/step_profile.sbatch "${LONG_ARGS[@]}" --max-kv-tokens 400000   # later wins
squeue -u "$USER" -o "%.10i %.20j %.8T %.20R"
