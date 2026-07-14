#!/bin/bash
#SBATCH --job-name=tfmx_giftft
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_giftft_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# exp-008 arm A: short low-LR fine-tune of the FIX G ep49 checkpoint with the
# GIFT-Eval train split massively upweighted (10% -> 50% sampling share), to
# test whether the small FIX G gain (0.1148 -> 0.1142) is share-limited.
# Recipe mirrors the Track A fine-tune probe (warm_start_hf: fresh optimizer,
# fully-annealed short schedule, lr 5x below pretrain).
# 2 ranks x 256 x accum 2 = pretrain-parity total batch 1024.
WARM_CKPT=/srv/disk00/ctadler/timesfm/outputs/pretrain/timesfmx_baseline/gift_eval_pretrain_trackb_p30_nosde_gift/timesfmx_trackb_p30_nosde_gift_0/HF_checkpoints/epoch_49-step_50000
DATA=gift_eval_pretrain_trackb_p30_nosde_giftft
RUN_NAME="timesfmx_giftft_q50_${RUN_SUFFIX:-0}"
export RUN_NAME DATA WARM_CKPT

srun echo "Start of gift fine-tune ${RUN_NAME} (data=${DATA})"
srun bash -c '
  exec python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data="${DATA}" \
  val_data=gift_eval_test \
  warm_start_hf="${WARM_CKPT}" \
  model.lr=1e-4 \
  model.num_warmup_steps=500 \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  trainer.max_epochs=6 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
'
