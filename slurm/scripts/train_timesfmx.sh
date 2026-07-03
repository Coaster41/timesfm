#!/bin/bash
#SBATCH --job-name=timesfmx
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/timesfmx_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --mem=128gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm
srun python -u -m cli.train -cp conf/pretrain \
  run_name=timesfmx_0 model=timesfmx_small \
  data=gift_eval_pretrain_moirai2 val_data=gift_eval_test \
  train_dataloader.batch_size=256 val_dataloader.batch_size=256 \
  train_dataloader.num_workers=6 seed=0
# NB (moirai2-reproduction-gap memory): 4 GPUs x 256 = effective 1024 vs the
# paper's 256; scale model.lr or per-GPU batch when matching paper recipes.
