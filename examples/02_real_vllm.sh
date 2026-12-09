#!/bin/bash
# Example 2: the nine real-vLLM runs (one L40S on PACE, Qwen2.5-7B-Instruct, vLLM's priority scheduler; report §6.2),
# scored against their deadlines and printed next to the simulator's prediction for each policy. Seconds, no data
# download: the runs are in results/traces/.
cd "$(dirname "$0")/.."
${PYTHON:-python} scripts/compare_vllm_edf.py results/traces/pressure-741827*_recompute_pool125000_*
