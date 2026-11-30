#!/bin/bash
# Every policy of the results slides on real vLLM (L40S, recompute, 125K-token pool, the pressure workload, deadline
# 4x): one job each, ~1-1.5 h and 24 GB. Submit from the repo root on a PACE login node; compare with
#   python scripts/compare_vllm_edf.py results/traces/pressure-*_recompute_pool125000_*
#   scripts/submit_vllm_policies.sh                  # all nine
#   scripts/submit_vllm_policies.sh fcfs edf myedf   # a subset
set -euo pipefail
POLICIES=("$@")
[[ ${#POLICIES[@]} -gt 0 ]] || POLICIES=(fcfs edf myedf myedf_oracle cachewise continuum las srpt lst)
[[ -f workloads/pressure_2026-08-16.priorities.json ]] || { echo "missing workloads/pressure_2026-08-16.priorities.json (git pull)"; exit 1; }
for p in "${POLICIES[@]}"; do
    POLICY="$p" sbatch --job-name="paa-vllm-$p" scripts/pressure_replay.sbatch
done
squeue -u "$USER" -o "%.10i %.22j %.8T %.20R"
