#!/bin/bash
#SBATCH --job-name=tfmx_parity
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_parity_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Fifth stall-ablation arm: full MoiraiX/Moirai2 recipe at reference size
# (384/6L, context_std + prefix-0.3 stats, prediction-only loss, iid masking,
# lr 1e-3, no loss clamp). Directly comparable in ABSOLUTE loss to uni2ts
# moirai2_repro_1 (train 0.39 ep0 -> 0.28 ep10). If this trains like the
# reference, the TimesFMX architecture port is sound and the stall is fully
# the TimesFM-native recipe; if it stalls too, the port is implicated.
RUN_NAME="timesfmx_ablate_parity_0"

srun echo "Start of ablation ${RUN_NAME}"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_moirai2_parity \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  trainer.max_epochs=20 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
