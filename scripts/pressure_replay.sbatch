#!/bin/bash
# Replay FreeInference sessions against vLLM with a small, fixed KV pool, to check the replay simulator
# under memory pressure: first a calibration (prefill, decode and post-eviction cost per token), then
# the closed-loop replay. One server per job, so run one job per KV mode.
#
#   sbatch scripts/pressure_replay.sbatch                         # recompute: vLLM alone, 125k-token pool
#   MODE=native sbatch --mem=64G scripts/pressure_replay.sbatch   # + vLLM's built-in CPU tier (CPU_GB, default 22)
#   MODE=native CPU_GB=7 sbatch scripts/pressure_replay.sbatch    # a CPU tier the size of the GPU pool
#   MODE=lmcache sbatch scripts/pressure_replay.sbatch            # LMCache instead (needs a matching lmcache)
#   POOL_TOKENS=400000 sbatch scripts/pressure_replay.sbatch      # roomy pool: the no-pressure reference
#   WORKLOAD=workloads/pressure_2026-08-16.json MAX_NUM_SEQS=8 sbatch ...
#   CONDA_ENV=$HOME/scratch/conda-envs/paa-lmcache MODE=lmcache sbatch ...   # an env with lmcache installed
#   VENV=$HOME/scratch/venvs/paa-lmcache MODE=lmcache sbatch ...   # or a venv layered on the conda env
#                                                          # (python -m venv --system-site-packages)
#   sbatch --time=00:20:00 scripts/pressure_replay.sbatch --limit-sessions 4   # smoke test (args go to replay)
#   POLICY=edf sbatch scripts/pressure_replay.sbatch              # EDF in vLLM: --scheduling-policy priority, each
#                                                                 # request's priority = its session's deadline
#   POLICY=fcfs sbatch ...; POLICY=edf sbatch ...                 # the pair to compare (scripts/compare_vllm_edf.py)
#   scripts/submit_vllm_policies.sh                               # all nine policies of the results slides
#   DEADLINE_SCALE=4                                              # deadline = arrival + scale x time alone (default 4)
#
# Every run logs each session's deadline (the replay simulator's rule: time alone on a typically busy L40S), so
# FCFS and EDF runs are scored the same way. The validated simulator predicts, for this workload with MODE=recompute:
# FCFS ~5% of sessions on time at 4x, EDF ~100% (real vLLM EDF can also preempt running requests; the simulator's
# does not).
#
# The 125k-token pool is the scaled-down equivalent (workload tokens / 16) of the simulator's 2M-token
# pool; CPU_GB 22 is ~3.2x the pool's 7 GB (Qwen2.5-7B: 56 KB per token), the DGX H100 ratio.
# Submit from the repo root. Expects the env at CONDA_ENV (default ~/scratch/conda-envs/paa; for
# MODE=lmcache one with lmcache installed, matching its vLLM) and a Qwen2.5-7B-Instruct snapshot in
# $HF_HOME. Results go to results/traces/pressure-<jobid>_<mode>_pool<N>/.
#SBATCH --job-name=paa-pressure
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "L40S"                  # one GPU type: the timings are compared with the simulator
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G                  # recompute used 11.6 GB; for MODE=native/lmcache ask more: sbatch --mem=64G ...
#SBATCH --time=01:30:00            # recompute FCFS took 66 min (startup + calibration + replay); EDF should be faster
#SBATCH --signal=B:TERM@300        # 5 min before the limit: stop and save what has been replayed
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODE="${MODE:-recompute}"                     # recompute | native | lmcache
POOL_TOKENS="${POOL_TOKENS:-125000}"
CPU_GB="${CPU_GB:-22}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"             # requests vLLM runs at once (the simulator's slots)
POLICY="${POLICY:-fcfs}"                      # fcfs (vLLM default) | edf | srpt | lst | las | continuum | cachewise
                                              # | myedf | myedf_oracle (see scripts/vllm_priorities.py)
DEADLINE_SCALE="${DEADLINE_SCALE:-4}"
WORKLOAD="${WORKLOAD:-workloads/pressure_2026-08-16.json}"
BLOCKS=$(( (POOL_TOKENS + 15) / 16 ))         # vLLM's KV block is 16 tokens
OUT="${TMPDIR:-/tmp}/paa-pressure-${SLURM_JOB_ID}"
NAME="pressure-${SLURM_JOB_ID}_${MODE}_pool${POOL_TOKENS}_${POLICY}"
mkdir -p "$OUT" logs results/traces

command -v conda >/dev/null || module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-$HOME/scratch/conda-envs/paa}"
if [[ -n "${VENV:-}" ]]; then    # packages installed there (lmcache) take precedence over the conda env's
    source "$VENV/bin/activate"
fi
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}" HF_HUB_OFFLINE=1

DEFAULT_MODEL=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/ 2>/dev/null | head -1 || true)
MODEL="${MODEL:-$DEFAULT_MODEL}"
[[ -n "$MODEL" ]] || { echo "no MODEL given and no Qwen2.5-7B-Instruct snapshot in $HF_HOME/hub"; exit 1; }
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  mode $MODE  pool $POOL_TOKENS tokens ($BLOCKS blocks)  policy $POLICY (deadline ${DEADLINE_SCALE}x)"
echo "vllm $(python -c 'import vllm; print(vllm.__version__)')"

read -ra EXTRA_VLLM_ARGS <<< "${VLLM_ARGS:-}"
KV_ARGS=()
SCHED_ARGS=()
case "$POLICY" in      # all but fcfs send per-request priorities (workloads/*.priorities.json, scripts/vllm_priorities.py)
    fcfs) ;;
    edf|srpt|lst|las|continuum|cachewise|myedf|myedf_oracle) SCHED_ARGS=(--scheduling-policy priority) ;;
    *) echo "unknown POLICY $POLICY"; exit 1 ;;
esac
case "$MODE" in
    recompute) ;;
    lmcache)
        python -c 'import lmcache; print("lmcache", getattr(lmcache, "__version__", "?"))' \
            || { echo "MODE=lmcache needs lmcache in the env: pip install lmcache (a version matching vLLM)"; exit 1; }
        # LMCache settings by environment; check these names against the installed version's docs
        export LMCACHE_CHUNK_SIZE=256 LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE="$CPU_GB"
        KV_ARGS=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}') ;;
    native)
        # vLLM's built-in CPU offloading. vLLM 0.31: SimpleCPUOffloadConnector, CPU memory in bytes
        # (kv_connector_extra_config "cpu_bytes_to_use"); other versions may name it differently.
        CPU_BYTES=$(( CPU_GB * 1000000000 ))
        KV_ARGS=(--kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$CPU_BYTES}}") ;;
    *) echo "unknown MODE $MODE"; exit 1 ;;
esac

PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
VLOG="logs/vllm-${SLURM_JOB_ID}.log"
SERVE=(vllm serve "$MODEL" --served-model-name Qwen/Qwen2.5-7B-Instruct --port "$PORT"
       --max-num-seqs "$MAX_NUM_SEQS" --max-model-len 32768 --num-gpu-blocks-override "$BLOCKS"
       --gpu-memory-utilization 0.90 --enable-prompt-tokens-details --enable-prefix-caching
       --generation-config vllm "${KV_ARGS[@]}" "${SCHED_ARGS[@]}" "${EXTRA_VLLM_ARGS[@]}")
export PAA_VLLM_CMD="${SERVE[*]}" PAA_KV_MODE="$MODE" PAA_POOL_TOKENS="$POOL_TOKENS" PAA_CPU_GB="$CPU_GB" \
       PAA_MAX_NUM_SEQS="$MAX_NUM_SEQS"
echo "${SERVE[*]}"
"${SERVE[@]}" > "$VLOG" 2>&1 &
VLLM_PID=$!
save() {   # copy whatever exists, also when the job is cut short (requests.jsonl is written as it goes)
    [[ -n "${SAVED:-}" ]] && return; SAVED=1
    cp "$VLOG" "$OUT/vllm.log" 2>/dev/null || true
    cp -r "$OUT" "results/traces/$NAME"
    echo "results: results/traces/$NAME"
}
trap 'save; kill $VLLM_PID 2>/dev/null || true' EXIT
trap 'echo "time limit near: stopping, saving a partial run"; kill $CHILD 2>/dev/null; STATUS=143; exit 143' TERM

for _ in $(seq 120); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited; see $VLOG"; exit 1; }
    sleep 5
done
curl -sf "localhost:$PORT/health" >/dev/null || { echo "vLLM not healthy after 10 min"; exit 1; }
sleep 1; grep -q '"GET /health' "$VLOG" || { echo "port $PORT is answered by another server, not this job's vLLM"; exit 1; }
echo "vLLM up on port $PORT"

URL="http://localhost:$PORT/v1"
# in the background + wait, so the TERM trap runs at once instead of after the step finishes
python scripts/pressure_replay.py calibrate --base-url "$URL" --pool-tokens "$POOL_TOKENS" --out "$OUT" & CHILD=$!
wait $CHILD || STATUS=$?
python scripts/pressure_replay.py replay --base-url "$URL" --workload "$WORKLOAD" --out "$OUT" \
    --policy "$POLICY" --deadline-scale "$DEADLINE_SCALE" "$@" & CHILD=$!
wait $CHILD || STATUS=$?
exit "${STATUS:-0}"
