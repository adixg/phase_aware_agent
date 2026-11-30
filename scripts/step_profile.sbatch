#!/bin/bash
# vLLM step time against the step's contents (decoding requests, prompt tokens, KV read), to fit the replay
# simulator's step-cost model. Same server flags as scripts/pressure_replay.sbatch, but up to 32 requests at
# once and the full KV pool. About 20-30 min on one L40S.
#
#   sbatch scripts/step_profile.sbatch
#   sbatch --time=00:20:00 scripts/step_profile.sbatch --smoke          # plumbing check (args go to the script)
#   VLLM_ARGS="--max-num-batched-tokens 8192" sbatch scripts/step_profile.sbatch   # another chunk budget
#   MAX_MODEL_LEN=131072 sbatch scripts/step_profile.sbatch --prompts ...           # long contexts (YaRN rope scaling)
#   sbatch -C H200 scripts/step_profile.sbatch       # another GPU (features: L40S, H100, H200, gpu-a100, ...)
#   scripts/submit_gpu_tests.sh                       # the three standard runs
#
# Submit from the repo root. Results: results/traces/stepprof-<jobid>/ (step_profile.jsonl, server.json, vllm.log).
#SBATCH --job-name=paa-stepprof
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C "L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
OUT="${TMPDIR:-/tmp}/paa-stepprof-${SLURM_JOB_ID}"
NAME="stepprof-${SLURM_JOB_ID}${TAG:+-$TAG}"
mkdir -p "$OUT" logs results/traces

command -v conda >/dev/null || module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-$HOME/scratch/conda-envs/paa}"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf_cache}" HF_HUB_OFFLINE=1
DEFAULT_MODEL=$(ls -d "$HF_HOME"/hub/models--${MODEL_ID//\//--}/snapshots/*/ 2>/dev/null | head -1 || true)
MODEL="${MODEL:-$DEFAULT_MODEL}"
[[ -n "$MODEL" ]] || { echo "no MODEL given and no $MODEL_ID snapshot in $HF_HOME/hub (download it on the login node)"; exit 1; }
# Past Qwen2.5's 32K positions: YaRN rope scaling, Qwen's documented way to 128K (VLLM_ALLOW_LONG_MAX_MODEL_LEN alone
# does not extend the rotary table, and job 7411329 hit a CUDA assert at position 32768). Compute cost is unchanged.
LONG_ARGS=()
if (( MAX_MODEL_LEN > 32768 )); then
    FACTOR=$(python -c "print(${MAX_MODEL_LEN} / 32768)")
    LONG_ARGS=(--hf-overrides "{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":${FACTOR},\"original_max_position_embeddings\":32768},\"max_position_embeddings\":${MAX_MODEL_LEN}}")
fi
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "vllm $(python -c 'import vllm; print(vllm.__version__)')"

read -ra EXTRA_VLLM_ARGS <<< "${VLLM_ARGS:-}"
PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
VLOG="logs/vllm-${SLURM_JOB_ID}.log"
SERVE=(vllm serve "$MODEL" --served-model-name "$MODEL_ID" --port "$PORT"
       --max-num-seqs "$MAX_NUM_SEQS" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90
       --enable-prompt-tokens-details --enable-prefix-caching --generation-config vllm "${LONG_ARGS[@]}" "${EXTRA_VLLM_ARGS[@]}")
echo "${SERVE[*]}"
"${SERVE[@]}" > "$VLOG" 2>&1 &
VLLM_PID=$!
save() {
    [[ -n "${SAVED:-}" ]] && return; SAVED=1
    cp "$VLOG" "$OUT/vllm.log" 2>/dev/null || true
    cp -r "$OUT" "results/traces/$NAME"
    echo "results: results/traces/$NAME"
}
trap 'save; kill $VLLM_PID 2>/dev/null || true' EXIT

for _ in $(seq 120); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited; see $VLOG"; exit 1; }
    sleep 5
done
curl -sf "localhost:$PORT/health" >/dev/null || { echo "vLLM not healthy after 10 min"; exit 1; }
sleep 1; grep -q '"GET /health' "$VLOG" || { echo "port $PORT is answered by another server, not this job's vLLM"; exit 1; }
echo "vLLM up on port $PORT"

python scripts/step_profile.py --base-url "http://localhost:$PORT/v1" --out "$OUT" --vllm-log "$VLOG" "$@"
