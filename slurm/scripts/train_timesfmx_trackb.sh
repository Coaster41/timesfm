#!/bin/bash
#SBATCH --job-name=tfmx_trackb
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_trackb_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Track B from-scratch retrain (uni2ts/.claude/HANDOFF_SYNTH_DATA.md §4):
# hpo50 control-arm recipe (min_scale=0.1, loss_clamp=3 -- the 2x2 showed the
# knobs don't matter), 50 epochs, on a Track B corpus mixture. Mixture ratio
# and +-SDE are the only axes swept:
#   ARM=p20_sde | p20_nosde | p30_sde | p30_nosde
# 2 ranks / 3 GPUs with PICK=2: use the 2 least-used GPUs of the allocation
# (a non-slurm labmate process squats ~14GiB on one markov-2 GPU).
#
# Usage: sbatch --export=ALL,ARM=p20_sde train_timesfmx_trackb.sh
ARM="${ARM:?set ARM=p20_sde|p20_nosde|p30_sde|p30_nosde}"
DATA="gift_eval_pretrain_trackb_${ARM}"
RUN_NAME="timesfmx_trackb_${ARM}_${RUN_SUFFIX:-0}"
export DATA RUN_NAME

PICK="${PICK:-2}"
if [ -n "${PICK}" ]; then
  TFMX_PICKED_GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v ids="${CUDA_VISIBLE_DEVICES}" \
        'BEGIN{n=split(ids,a,","); for(i=1;i<=n;i++) ok[a[i]]=1} ok[$1]{print $2, $1}' \
    | sort -n | head -n "${PICK}" | awk '{print $2}' | paste -sd,)
  export TFMX_PICKED_GPUS
  echo "PICK=${PICK}: using GPUs ${TFMX_PICKED_GPUS} of allocation ${CUDA_VISIBLE_DEVICES}"
fi

srun echo "Start of Track B retrain arm ${RUN_NAME}"
srun bash -c '
  if [ -n "${TFMX_PICKED_GPUS:-}" ]; then export CUDA_VISIBLE_DEVICES="${TFMX_PICKED_GPUS}"; fi
  exec python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data="${DATA}" \
  val_data=gift_eval_test \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  trainer.max_epochs=50 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
'
