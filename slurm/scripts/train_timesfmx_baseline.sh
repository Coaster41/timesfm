#!/bin/bash
#SBATCH --job-name=tfmx_baseline
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_baseline_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --mem=196gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# ~30M TimesFMX baseline (512/1536/11L/8H = 30.76M), TimesFM-native recipe.
# 6-GPU DDP via srun (devices=auto per task, the proven markov-2 pattern).
# loss_scale defaults to 50 (backprop only; logged loss is raw). wandb logs online
# to project "timesfmx" as run "timesfmx_baseline_0".
# 50 epochs: baseline_5 saturated downstream by ~ep44 (GIFT-Eval WQL ep44
# 0.1186 vs ep96 0.1202); num_training_steps follows max_epochs so the LR
# schedule anneals fully within the 50.
RUN_NAME="${RUN_NAME:-timesfmx_baseline_2}"

srun echo "Start of training ${RUN_NAME}"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  trainer.max_epochs=50 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  seed=0
