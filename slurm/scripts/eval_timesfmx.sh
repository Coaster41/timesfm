#!/bin/bash
#SBATCH --job-name=eval_timesfmx
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/eval_timesfmx_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=8        # 8 tasks * 8 cpus = 64 cpus
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --mem=64gb

# GIFT-Eval for TimesFMX. Mirrors gift-eval/slurm/scripts/run_eval.sh but runs
# from the gift-eval repo (evaluate_worker.py dispatches on the "timesfmx"
# prefix in --model-name). The worker uses TimesFMXForecast.predict(), so the
# gluonts create_predictor unpack seam does not apply here.
set -euo pipefail

GIFT_EVAL_DIR="/srv/disk00/ctadler/gift-eval"

# ---- Edit me (overridable via sbatch --export=ALL,MODEL_NAME=...,MODEL_PATH=...) ----
MODEL_NAME="${MODEL_NAME:-timesfmx_baseline_0}"
MODEL_PATH="${MODEL_PATH:-/srv/disk00/ctadler/timesfm/outputs/pretrain/timesfmx/gift_eval_pretrain_moirai2/timesfmx_baseline_0/HF_checkpoints/last}"

CHECKPOINT_TYPE="${CHECKPOINT_TYPE:-hf}"
OUTPUT_DIR="${OUTPUT_DIR:-${GIFT_EVAL_DIR}/results/${MODEL_NAME}}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-4000}"
BATCH_SIZE="${BATCH_SIZE:-128}"

# AR decode knobs (see evaluate_worker.py timesfmx branch). Defaults: naive AR,
# single_pass_horizon from the checkpoint's num_predict_token.
export TFMX_AR_METHOD="${TFMX_AR_METHOD:-naive}"
# export TFMX_SPH=128   # single_pass_horizon override (optional)
# -----------------

mkdir -p "$OUTPUT_DIR"
cd "$GIFT_EVAL_DIR"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "Launching parallel TimesFMX evaluators on $(hostname) (AR=${TFMX_AR_METHOD})"

srun --kill-on-bad-exit=0 python -u moiraic_eval/evaluate_worker.py \
    --model-name      "$MODEL_NAME" \
    --model-path      "$MODEL_PATH" \
    --checkpoint-type "$CHECKPOINT_TYPE" \
    --output-dir      "$OUTPUT_DIR" \
    --context-length  "$CONTEXT_LENGTH" \
    --batch-size      "$BATCH_SIZE" \
    --max-prediction-length 64

echo "All ranks finished. Merging results..."
python moiraic_eval/merge_results.py --output-dir "$OUTPUT_DIR"
