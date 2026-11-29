#!/bin/bash
# The FreeInference peak-sized burst grid (results/summary/burst/freeinference_peak_all.txt): 28 days x 3 bursts
# x 9 deadline scales x 2 pools x 3 tiers x 7 schedulers = 31,752 replays, ~20 h on a laptop, ~1-2 h on 32 cores.
#
#   sbatch scripts/burst_grid.sbatch
#   sbatch scripts/burst_grid.sbatch --days 2026-07-12,2026-07-13      # args go to burst_eval (later ones win)
#
# Submit from the repo root. Needs the replay's sessions in data/freeinference/compact (from a laptop:
#   rsync -a data/freeinference/compact pace:phase_aware_agent/data/freeinference/ ).
# Results: data/freeinference/burst/peak_<jobid>.jsonl and results/summary/burst/freeinference_peak_<jobid>.txt.
#SBATCH --job-name=paa-burstgrid
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data/freeinference/burst results/summary/burst
command -v conda >/dev/null || module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-$HOME/scratch/conda-envs/paa}"
python -c 'import numpy, orjson' || { echo "the env needs numpy and orjson"; exit 1; }
[[ -d data/freeinference/compact ]] || { echo "no data/freeinference/compact: copy it from the laptop (see the header)"; exit 1; }

OUT="data/freeinference/burst/peak_${SLURM_JOB_ID}.jsonl"
PYTHONPATH=. python -m analysis.replay.burst_eval \
    --days 2026-07-12,2026-07-13,2026-07-14,2026-07-15,2026-07-16,2026-07-17,2026-07-18,2026-07-19,2026-07-20,2026-07-21,2026-07-22,2026-07-23,2026-07-24,2026-07-25,2026-07-26,2026-07-27,2026-07-28,2026-07-29,2026-07-30,2026-07-31,2026-08-01,2026-08-02,2026-08-03,2026-08-04,2026-08-05,2026-08-06,2026-08-07,2026-08-08 \
    --load-basis peak --loads 0.95 --window 3600 --bursts 1,4,16 --scales 1.1,1.2,1.3,1.5,2,3,5,8,12 \
    --kv 1000000,2000000 --tiers "recompute;CPU tier 1x, shared link;CPU tier 3.2x, shared link" \
    --schedulers "FCFS + LRU (vLLM);EDF + LRU;Continuum (TTL pins);CacheWise;oracle SRPT;EDF + oracle eviction;oracle LLF + oracle eviction" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT" "$@" | tee "results/summary/burst/freeinference_peak_${SLURM_JOB_ID}.txt"
echo "results: $OUT, results/summary/burst/freeinference_peak_${SLURM_JOB_ID}.txt"
