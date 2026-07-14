#!/bin/bash
#SBATCH --job-name=tfmx_trackb_gift
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_trackb_gift_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --mem=160gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# FIX G run: exp-006 winning mix (p30_nosde) + GIFT-Eval train split at 10%
# share (uni2ts .claude/HANDOFF_MOIRAI2_PARITY.md FIX G). Same hpo50 control
# recipe and same TOTAL batch as the exp-006 arms: 4 ranks x 256 x accum 1
# = 1024 (previously 2 ranks x 256 x accum 2). No PICK: remaining GPU users
# are SLURM-tracked now, so the gres allocation is trustworthy.
#
# Usage: sbatch train_timesfmx_trackb_gift.sh
#        NGPU-agnostic overrides: sbatch --export=ALL,ACCUM=2 ... (keep
#        ranks*256*ACCUM = 1024 if the allocation changes)
ARM="${ARM:-p30_nosde_gift}"
DATA="gift_eval_pretrain_trackb_${ARM}"
RUN_NAME="timesfmx_trackb_${ARM}_${RUN_SUFFIX:-0}"
ACCUM="${ACCUM:-1}"
export DATA RUN_NAME ACCUM

srun echo "Start of FIX G retrain ${RUN_NAME} (data=${DATA})"
srun bash -c '
  exec python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data="${DATA}" \
  val_data=gift_eval_test \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  trainer.max_epochs=50 \
  trainer.accumulate_grad_batches="${ACCUM}" \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
'
