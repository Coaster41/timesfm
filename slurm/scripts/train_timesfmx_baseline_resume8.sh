#!/bin/bash
#SBATCH --job-name=tfmx_baseline
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_baseline_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --mem=380gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Resume timesfmx_baseline_5 on 8 GPUs (was 4). Total batch stays 256
# (DataModule divides by world_size -> 32/GPU); optimizer steps per epoch,
# LR schedule, and all hyperparameters unchanged. ckpt_path restores
# epoch/step/optimizer/LR state from the Lightning checkpoint.
RUN_NAME="${RUN_NAME:-timesfmx_baseline_5}"
CKPT="${CKPT:?set CKPT=/path/to/last.ckpt}"

srun echo "Resuming ${RUN_NAME} from ${CKPT} on 8 GPUs"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  ckpt_path="${CKPT}" \
  seed=0
