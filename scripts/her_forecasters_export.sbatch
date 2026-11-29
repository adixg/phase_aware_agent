#!/bin/bash
# Track 1's forecasters (turn table, session table, tool + duration + session rollout) at every admitted request of
# Aug 16 - Sep 1, for the replay's give-up policies: scripts/her_forecasters_export.py on a CPU node. It loads
# 13 weeks of her rows into memory, too much for the laptop.
#
#   sbatch scripts/her_forecasters_export.sbatch
#   sbatch scripts/her_forecasters_export.sbatch --samples 16      # args go to the script
#
# Submit from the repo root. Uses a worktree of Mallika's branch (updated to its latest commit) and builds her rows
# there once if missing (~5-10 min). Needs data/freeinference/release (see her analysis/dag/README.md).
# Results: results/forecasts/herfc-<jobid>/{turn,session,rollout}.jsonl (copy them to the laptop's data/herfc/).
#SBATCH --job-name=paa-herfc
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REPO="$PWD"
WT="${WT:-$HOME/scratch/paa-track1-wt}"
BRANCH="${BRANCH:-origin/track1/proportional-deadline-online}"
OUT="$REPO/results/forecasts/herfc-${SLURM_JOB_ID}"
mkdir -p logs "$OUT"

command -v conda >/dev/null || module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-$HOME/scratch/conda-envs/paa}"
python -c 'import numpy, orjson, zstandard' || { echo "the env needs numpy, orjson and zstandard"; exit 1; }

[[ -d data/freeinference/release ]] || { echo "no data/freeinference/release: download it first (her README, step 1)"; exit 1; }
git fetch -q origin
if [[ ! -d "$WT" ]]; then
    git worktree add -q --detach "$WT" "$BRANCH"
else
    git -C "$WT" checkout -q --detach "$BRANCH"
fi
echo "track 1 code: $(git -C "$WT" log -1 --oneline)"
mkdir -p "$WT/data/freeinference"
[[ -e "$WT/data/freeinference/release" ]] || ln -s "$REPO/data/freeinference/release" "$WT/data/freeinference/release"

cd "$WT"
export PYTHONPATH="$WT:$REPO/scripts"
if [[ ! -f data/freeinference/dag_all/online_rows.csv.gz || ! -f data/freeinference/dag_all/session_rows.csv.gz ]]; then
    echo "building her rows (once)"
    [[ -d data/freeinference/dag_all ]] || python -m analysis.dag.build --week all --out data/freeinference/dag_all
    [[ -f data/freeinference/dag_all/online_rows.csv.gz ]] || python -m analysis.dag.online data/freeinference/dag_all
    [[ -f data/freeinference/dag_all/session_rows.csv.gz ]] || python -m analysis.dag.session data/freeinference/dag_all
fi
/usr/bin/time -v python "$REPO/scripts/her_forecasters_export.py" "$OUT" --workers "${SLURM_CPUS_PER_TASK:-8}" "$@" 2>&1 \
    | grep -v "^\s*\(Page\|Swap\|File\|Socket\|Signal\|Vol\|Invol\|Average\|Exit\|Minor\|Major\|Percent\|System\|User\)"
echo "results: results/forecasts/herfc-${SLURM_JOB_ID}"
