#!/bin/bash
#SBATCH --job-name=tfmx_synthft
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_synthft_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --mem=192gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Track A causal probe (uni2ts/.claude/HANDOFF_SYNTH_DATA.md §A.2): fine-tune
# the hpo50 relaxed ep49 checkpoint with the current mix + synth_stress_v0 at
# ~12% sampling share, against a no-synth control arm that isolates "more steps
# at low LR" from "the new data". Weights warm-start via warm_start_hf (fresh
# optimizer + fully-annealed 8-epoch LR schedule); lr is 5x below pretrain.
#
# Prereq: the synth corpus must exist under LOTSA_V1_PATH:
#   python -m uni2ts.data.builder.lotsa_v1.synth_stress --num-series 500000
#
# Usage: sbatch --export=ALL,ARM=<synth|control> finetune_timesfmx_synth.sh
# ACCUM=2 halves the per-GPU micro-batch (same effective batch 256) -- needed
# when a markov-2 GPU is partially occupied by external processes.
ARM="${ARM:?set ARM=synth|control}"

WARM_CKPT=/srv/disk00/ctadler/timesfm/outputs/pretrain/timesfmx_baseline/gift_eval_pretrain_moirai2/timesfmx_hpo50_relaxed_0/HF_checkpoints/epoch_49-step_50000

case "$ARM" in
  synth)   DATA=gift_eval_pretrain_moirai2_synthstress ;;
  control) DATA=gift_eval_pretrain_moirai2 ;;
  *) echo "unknown ARM=$ARM" && exit 1 ;;
esac

RUN_NAME="timesfmx_synthft_${ARM}_${RUN_SUFFIX:-0}"
# the srun payload is a child bash (for the CUDA_VISIBLE_DEVICES override), so
# everything it interpolates must be in its environment
export RUN_NAME DATA WARM_CKPT

# PICK=n: use only the n least-memory-used GPUs of the job's allocation. A
# non-slurm process (labmate experiment) squats ~14GiB on a markov-2 GPU, so a
# rank landing there OOMs; pair PICK with matching sbatch --ntasks/--gres, e.g.
#   sbatch --gres=gpu:3 --ntasks=2 --ntasks-per-node=2 \
#     --export=ALL,ARM=synth,ACCUM=2,PICK=2 finetune_timesfmx_synth.sh
if [ -n "${PICK:-}" ]; then
  TFMX_PICKED_GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v ids="${CUDA_VISIBLE_DEVICES}" \
        'BEGIN{n=split(ids,a,","); for(i=1;i<=n;i++) ok[a[i]]=1} ok[$1]{print $2, $1}' \
    | sort -n | head -n "${PICK}" | awk '{print $2}' | paste -sd,)
  export TFMX_PICKED_GPUS
  echo "PICK=${PICK}: using GPUs ${TFMX_PICKED_GPUS} of allocation ${CUDA_VISIBLE_DEVICES}"
fi

srun echo "Start of Track A fine-tune arm ${RUN_NAME}"
srun bash -c '
  if [ -n "${TFMX_PICKED_GPUS:-}" ]; then export CUDA_VISIBLE_DEVICES="${TFMX_PICKED_GPUS}"; fi
  exec python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data="${DATA}" \
  val_data=gift_eval_test \
  warm_start_hf="${WARM_CKPT}" \
  model.lr=1e-4 \
  model.num_warmup_steps=500 \
  trainer.max_epochs=8 \
  trainer.accumulate_grad_batches="${ACCUM:-1}" \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
'
