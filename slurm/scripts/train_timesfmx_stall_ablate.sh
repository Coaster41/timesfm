#!/bin/bash
#SBATCH --job-name=tfmx_ablate
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_ablate_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Stall ablations for timesfmx_baseline_4 (see .claude/HANDOFF_TIMESFMX_STALL.md).
# Each arm = baseline_4 config (min_scale=0.1, loss_clamp=3, revin_causal,
# loss_positions=all) + ONE delta, 20 epochs, 2-GPU DDP. Control curve =
# baseline_4 itself (flat at ~0.66 by ep6). Read: does train loss keep
# descending past ep10?
#
# Usage: sbatch --export=ALL,ARM=<norm|clamp|minscale|losspos> train_timesfmx_stall_ablate.sh
ARM="${ARM:?set ARM=norm|clamp|minscale|losspos}"

case "$ARM" in
  norm)      # suspect 1 (decisive): MoiraiX-style normalization
    EXTRA=(model.module_kwargs.norm_mode=context_std model.module_kwargs.min_scale=1e-5) ;;
  clamp)     # suspect 2: loss_clamp=3 zeroing gradient on the hard tail
    EXTRA=(model.loss_func.loss_clamp=50) ;;
  minscale)  # decouple the 0.1 scale floor from causal running stats
    EXTRA=(model.module_kwargs.min_scale=1e-5) ;;
  losspos)   # suspect 3: dense loss on all positions vs prediction window
    EXTRA=(model.loss_func.loss_positions=prediction) ;;
  *) echo "unknown ARM=$ARM" && exit 1 ;;
esac

RUN_NAME="timesfmx_ablate_${ARM}_${RUN_SUFFIX:-0}"

srun echo "Start of ablation ${RUN_NAME}"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  trainer.max_epochs=20 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  "${EXTRA[@]}" \
  seed=0
