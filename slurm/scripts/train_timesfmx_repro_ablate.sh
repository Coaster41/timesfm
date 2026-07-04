#!/bin/bash
#SBATCH --job-name=tfmx_repro
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_repro_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# Sixth stall-ablation arm: TimesFMX under uni2ts moirai2_repro_1's ACTUAL
# healthy recipe (NOT the broken paper-parity recipe, whose MoiraiX twin
# moirai2_repro_parity_0 exploded to loss ~2700):
#   patch 16, max_seq_len 512, mask_inputs=true (BERT), context-std scaler
#   min_scale=1e-5 over full context, fixed 50% MaskedPrediction suffix,
#   prediction-window loss, lr 1e-3. Reference curve: train 0.391 (ep0) ->
#   0.284 (ep10) -> 0.276 (ep20). If this arm tracks it, the architecture
#   port is sound; if it stalls high, the port is implicated.
RUN_NAME="timesfmx_ablate_repro_${RUN_SUFFIX:-0}"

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
  model.module_kwargs.patch_size=16 \
  model.module_kwargs.max_seq_len=512 \
  model.module_kwargs.mask_inputs=true \
  model.module_kwargs.scale_prefix_ratio=null \
  model.min_mask_ratio=0.5 \
  model.max_mask_ratio=0.5 \
  model.cpm_pred_c_mask_max=4 \
  model.cpm_pred_p_mask_max=0 \
  model.cpm_pred_p_fixed=null \
  model.zscore_filter_prefix_ratio=null \
  +model.loss_func.mean_head=null \
  seed=0
