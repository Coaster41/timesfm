#!/bin/bash
#SBATCH --job-name=tfmx_baseline
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_baseline_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:6
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=6
#SBATCH --mem=196gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# ~30M TimesFMX baseline (512/1536/11L/8H = 30.76M), TimesFM-native recipe.
# 6-GPU DDP via srun (devices=auto per task, the proven markov-2 pattern).
# Per-GPU batch 64 uses ~17.5 GB / 24 GB (A5000); effective batch = 6 * 64 = 384.
# loss_scale defaults to 50 (backprop only; logged loss is raw). wandb logs online
# to project "timesfmx" as run "timesfmx_baseline_0".
RUN_NAME="${RUN_NAME:-timesfmx_baseline_0}"

srun echo "Start of training ${RUN_NAME}"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  train_dataloader.batch_size=64 \
  val_dataloader.batch_size=64 \
  train_dataloader.num_workers=4 \
  seed=0
