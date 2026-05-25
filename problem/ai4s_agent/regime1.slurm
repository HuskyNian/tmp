#!/bin/bash --login
#
# CSF3 Slurm array job for screening ZINC250K against the AI4S target.
#
# This launches 40 independent array tasks. Each task evaluates one shard of
# ZINC250K using AutoDock Vina and writes one CSV containing all scores for that
# shard. No top-k aggregation is done here; merge/rank the 40 CSV files later.
#
# Submit from the ExLLM repository root:
#   sbatch problem/ai4s_agent/regime1.slurm
#
# Expected outputs:
#   problem/ai4s_agent/zinc250k_shard_scores/zinc250k_scores_shard00_of40.csv
#   ...
#   problem/ai4s_agent/zinc250k_shard_scores/zinc250k_scores_shard39_of40.csv

#SBATCH -J ai4s_zinc250k
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 1-0
#SBATCH -a 0-39%40
#SBATCH -o problem/ai4s_agent/slurm_logs/%x_%A_%a.out
#SBATCH -e problem/ai4s_agent/slurm_logs/%x_%A_%a.err

set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2

cd "${SLURM_SUBMIT_DIR:-$PWD}"

LOG_DIR="problem/ai4s_agent/slurm_logs"
OUT_DIR="problem/ai4s_agent/zinc250k_shard_scores"
mkdir -p "$LOG_DIR" "$OUT_DIR"

# Override these at submission time if your CSF environment differs, e.g.
#   sbatch --export=ALL,PYTHON_BIN=/path/to/python problem/ai4s_agent/regime1.slurm
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniforge3/envs/ai/bin/python}"

NUM_SHARDS=40
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
SHARD_PADDED="$(printf "%02d" "$SHARD_INDEX")"

DATASET="problem/ai4s_agent/zinc250k.csv"
SCRIPT="problem/ai4s_agent/screen_zinc250k.py"
SCORES="${OUT_DIR}/zinc250k_scores_shard${SHARD_PADDED}_of${NUM_SHARDS}.csv"

# Keep this low for initial screening. Increase only if runtime is acceptable.
EXHAUSTIVENESS="${EXHAUSTIVENESS:-1}"
BOX_MARGIN="${BOX_MARGIN:-8.0}"
FLUSH_EVERY="${FLUSH_EVERY:-50}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-2}}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not found or not executable: $PYTHON_BIN" >&2
  exit 2
fi

if [[ ! -f "$DATASET" ]]; then
  echo "Dataset not found: $DATASET" >&2
  echo "Run once before submitting, for example:" >&2
  echo "  $PYTHON_BIN $SCRIPT --download-only" >&2
  exit 2
fi

echo "host=$(hostname)"
echo "job=${SLURM_JOB_ID:-NA} array=${SLURM_ARRAY_JOB_ID:-NA} task=${SHARD_INDEX}/${NUM_SHARDS}"
echo "python=$PYTHON_BIN"
echo "dataset=$DATASET"
echo "scores=$SCORES"
echo "exhaustiveness=$EXHAUSTIVENESS box_margin=$BOX_MARGIN workers=$WORKERS flush_every=$FLUSH_EVERY"

CMD=(
  "$PYTHON_BIN" "$SCRIPT"
  --dataset "$DATASET"
  --scores "$SCORES"
  --num-shards "$NUM_SHARDS"
  --shard-index "$SHARD_INDEX"
  --workers "$WORKERS"
  --exhaustiveness "$EXHAUSTIVENESS"
  --box-margin "$BOX_MARGIN"
  --flush-every "$FLUSH_EVERY"
  --resume
  --no-write-top
)

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
