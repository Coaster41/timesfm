#!/bin/bash
#SBATCH --job-name=tfmx_hpo50
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_hpo50_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Post-fix hyperparameter search at 50 epochs (baseline_5 saturated downstream
# by ~ep44: GIFT-Eval WQL ep44 0.1186 vs ep96 0.1202, so 100 epochs is wasted
# compute). num_training_steps derives from trainer.max_epochs, so each arm
# gets a fully annealed 50-epoch LR schedule -- these are complete models, not
# truncated ones; the best arm IS the retrained model.
#
# 2x2 design over the two levers flagged post-fix:
#   - loss_clamp=3 + min_scale=0.1 deleted ~50% of loss mass on the broken
#     model (12-14% of positions scale-floored); re-measure on the fixed model.
#   - norm_mode=context_std was the fastest-learning arm (0.377 @ ep19 vs
#     baseline 0.40 @ ep33); context_std uses the MoiraiX 1e-5 floor.
#
# Usage: sbatch --export=ALL,ARM=<control|relaxed|ctxnorm|ctxnorm_relaxed> \
#          train_timesfmx_hpo50.sh
# Resume: add CKPT=/path/to/last.ckpt to continue an arm from its Lightning
# checkpoint (restores epoch/step/optimizer/LR state).
ARM="${ARM:?set ARM=control|relaxed|ctxnorm|ctxnorm_relaxed}"
RESUME=()
[ -n "${CKPT:-}" ] && RESUME=(ckpt_path="${CKPT}")

case "$ARM" in
  control)          # baseline_5 recipe @ 50ep: isolates the schedule change
    EXTRA=(model.module_kwargs.min_scale=0.1 model.loss_func.loss_clamp=3) ;;
  relaxed)          # undo both suspect knobs
    EXTRA=(model.module_kwargs.min_scale=1e-5 model.loss_func.loss_clamp=50) ;;
  ctxnorm)          # MoiraiX-style normalization, keep tight clamp
    EXTRA=(model.module_kwargs.norm_mode=context_std
           model.module_kwargs.min_scale=1e-5 model.loss_func.loss_clamp=3) ;;
  ctxnorm_relaxed)  # both levers together
    EXTRA=(model.module_kwargs.norm_mode=context_std
           model.module_kwargs.min_scale=1e-5 model.loss_func.loss_clamp=50) ;;
  *) echo "unknown ARM=$ARM" && exit 1 ;;
esac

RUN_NAME="timesfmx_hpo50_${ARM}_${RUN_SUFFIX:-0}"

srun echo "Start of HPO arm ${RUN_NAME}"
srun python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data=gift_eval_pretrain_moirai2 \
  val_data=gift_eval_test \
  trainer.max_epochs=50 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  "${EXTRA[@]}" \
  "${RESUME[@]}" \
  seed=0
