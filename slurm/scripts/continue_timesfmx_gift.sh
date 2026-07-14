#!/bin/bash
#SBATCH --job-name=tfmx_giftcont
#SBATCH --output=/srv/disk00/ctadler/timesfm/slurm/logs/tfmx_giftcont_%j.txt
#SBATCH --partition=datalab.p
#SBATCH --nodelist=markov-2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=96gb
set -euo pipefail
cd /srv/disk00/ctadler/timesfm

# exp-008 arm B: continue the FIX G run (epochs 50 -> 100) via ckpt_path
# resume. Extending max_epochs stretches the cosine schedule to 100k steps, so
# the restored scheduler resumes at ~2.9e-4 (a warm restart approximating the
# 100-epoch-from-scratch trajectory at step 50k). Optimizer state, epoch/step
# counters, and the run dir (HF snapshots every 5 epochs) all continue.
# 2 ranks x 256 x accum 2 = same 1024-sample optimizer batch, 1000 steps/epoch.
RUN_NAME="timesfmx_trackb_p30_nosde_gift_${RUN_SUFFIX:-0}"
DATA=gift_eval_pretrain_trackb_p30_nosde_gift
CKPT=/srv/disk00/ctadler/timesfm/outputs/pretrain/timesfmx_baseline/gift_eval_pretrain_trackb_p30_nosde_gift/timesfmx_trackb_p30_nosde_gift_0/checkpoints/last.ckpt
export RUN_NAME DATA CKPT

# PICK=n with sbatch --gres=gpu:<n+1>: use the n least-memory-used GPUs of the
# allocation (untracked non-gres processes squat markov-2 GPUs).
if [ -n "${PICK:-}" ]; then
  TFMX_PICKED_GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', ' -v ids="${CUDA_VISIBLE_DEVICES}" \
        'BEGIN{n=split(ids,a,","); for(i=1;i<=n;i++) ok[a[i]]=1} ok[$1]{print $2, $1}' \
    | sort -n | head -n "${PICK}" | awk '{print $2}' | paste -sd,)
  export TFMX_PICKED_GPUS
  echo "PICK=${PICK}: using GPUs ${TFMX_PICKED_GPUS} of allocation ${CUDA_VISIBLE_DEVICES}"
fi

srun echo "Continue FIX G run ${RUN_NAME} to 100 epochs (resume ${CKPT})"
srun bash -c '
  if [ -n "${TFMX_PICKED_GPUS:-}" ]; then export CUDA_VISIBLE_DEVICES="${TFMX_PICKED_GPUS}"; fi
  exec python -u -m cli.train \
  -cp conf/pretrain \
  run_name="${RUN_NAME}" \
  model=timesfmx_baseline \
  data="${DATA}" \
  val_data=gift_eval_test \
  ckpt_path="${CKPT}" \
  model.module_kwargs.min_scale=0.1 \
  model.loss_func.loss_clamp=3 \
  trainer.max_epochs=100 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=256 \
  val_dataloader.batch_size=256 \
  train_dataloader.num_workers=4 \
  seed=0
'
