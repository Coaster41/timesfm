# HANDOFF: TimesFMX port — progress (PRs 1–4 done, PRs 5–6 remain)

**Audience:** a fresh Claude Code session continuing the TimesFMX port in
`/srv/disk00/ctadler/timesfm`.
**Written:** 2026-07-03, after completing PRs 1–4.
**Spec:** the full plan is `/srv/disk00/ctadler/timesfm/.claude/HANDOFF_TIMESFMX_TRAINING.md`
(read PR 5 = lines ~1014–1062, PR 6 = lines ~1066–1092). This file records what is
DONE, how to run it, gotchas discovered, and exactly what remains.

## Branch / commits
Working on branch **`timesfmx-port`** (branched from `main`). Four commits landed,
one per PR — do NOT squash; keep committing per-PR:
- `TimesFMX PR1` — TimesFMXModule + backward-compatible layer patches
- `TimesFMX PR2` — dense QuantileMTPLoss + NMAEMetric
- `TimesFMX PR3` — data pipeline, Lightning, Hydra CLI, SLURM
- `TimesFMX PR4` — forecaster (AR methods, trajectory sampling, posthoc)

## Environment (already set up — do NOT reinstall)
- The `python` on PATH is the uni2ts venv (`/srv/disk00/ctadler/uni2ts/venv`).
  Both `timesfm` (this repo) and `uni2ts` are installed editable in it.
- `timesfm` was installed editable with `pip install -e . --no-deps` (a stale v2.0.0
  copy in site-packages was replaced). If `import timesfm.torch.transformer` does not
  resolve to `/srv/disk00/ctadler/timesfm/src/...`, re-run that.
- `.env` (gitignored) at repo root points GIFT_EVAL_PRETRAIN_PATH / LOTSA_V1_PATH /
  GIFT_EVAL_TEST_PATH at the uni2ts `datasets/` dirs. Copied from uni2ts/.env.
- `ruff` is installed; repo style is **2-space indent, 88 cols**. Run
  `python -m ruff format <files>` and `python -m ruff check <files>` before committing.

## Tests — how to run
```
python -m pytest tests/ -q --ignore=tests/test_model_loading.py
```
**87 pass.** `test_model_loading.py` is excluded on purpose: it imports the flax stack
which needs `einshape` (not installed). The handoff says the flax stack is untouched;
leave it excluded. New test files added: `test_timesfmx_module.py` (PR1),
`test_timesfmx_loss.py` (PR2), `test_timesfmx_forecast.py` (PR4).

## What each PR delivered (all in `src/timesfm/pretrain/`)
- **PR1 `module.py`** — `TimesFMXModule`. Flags: causal, mask_inputs, predict_next,
  num_predict_token, predict_mean, norm_mode (revin_causal|context_std|none),
  train_scale_full_observed, scale_prefix_ratio, use_continuous_quantile_head. Dense
  MoiraiX batch contract in; returns `(preds, target, loc, scale)`, preds `(B,S,o*H)`.
  200M-dim state-dict is a superset of `TimesFM_2p5_200M_torch_module` (== when the
  continuous head is on) → warm-start ready. Layer patches in
  `src/timesfm/torch/transformer.py` (`make_attn_mask` gains `causal`;
  MHA/Transformer forward accept `attn_mask` + `positions`) are additive/back-compat.
  A pad-row attention **diagonal safety** prevents softmax NaN poisoning the loss.
- **PR2 `loss.py`** — `QuantileMTPLoss` (pinball over npt patches, `(o,H)` head layout,
  mean head at index 0, per-position loc/scale, `loss_positions` all|prediction) +
  `NMAEMetric`. Matches packed MoiraiX semantics incl. per-offset partial-window
  masking at the pad boundary. NOTE: `loss_positions="prediction"` uses
  **target-window** masking (a target patch trains iff *it* is in the prediction
  window), a deliberate deviation from the handoff's source-position wording so
  boundary forecasts stay in the loss — matches MoiraiX exactly.
- **PR3 `lightning.py`, `data.py`, `cli/`, `slurm/`** — `TimesFMXPretrain` (port of
  MoiraiXPretrain, univariate max_dim=1). CLI at `cli/train.py`, configs at
  `cli/conf/pretrain/` (default.yaml uses **PadCollate**; `data/` and `val_data/` are
  **symlinks** into uni2ts configs; models: `timesfmx_small`, `timesfmx_moirai2_parity`,
  `timesfmx_200m`). `slurm/scripts/train_timesfmx.sh`.
  **`ResilientDataset` (data.py)** wraps the dataset: univariate draws on the mixed
  corpus hit ~12% entirely-too-short sub-datasets (uni2ts retries only within a
  sub-dataset); it resamples a fresh global index to skip them. Without it training
  crashes (`low >= high` / `max_patches=1`). Verified end-to-end on cuda:7: trains,
  validates (logs NMAEMetric), writes HF checkpoint, round-trips via
  `TimesFMXModule.from_pretrained`.
- **PR4 `forecast.py`, `distributions.py`** — `TimesFMXForecast`. Full-resweep AR,
  ar_method None/naive/branch/trajectory, single_pass_horizon, freeze_stats_in_ar,
  trajectory MC (ar_num_trajectories/ar_u_scheme), posthoc (fix_quantile_crossing,
  infer_is_positive, force_flip_invariance), GluonTS create_predictor/predict.
  Fixed two real bugs in the subagent draft (branch/trajectory multi-step merge
  indexing; final block not committed before trajectory aggregation).

## Gotchas discovered (will bite the next session)
1. **Hydra warmup assertion.** `num_training_steps = max_epochs * num_batches_per_epoch`.
   Smoke runs with tiny `num_batches_per_epoch` trip
   `assert num_warmup_steps <= num_training_steps`. Override `model.num_warmup_steps=5`.
2. **Smoke run recipe that works** (offline wandb, small batch to fit one GPU):
   ```
   WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   python -u -m cli.train -cp conf/pretrain run_name=smoke model=timesfmx_small \
     data=gift_eval_pretrain_moirai2 val_data=gift_eval_test \
     trainer.max_epochs=1 train_dataloader.num_batches_per_epoch=30 \
     val_dataloader.num_batches_per_epoch=5 trainer.limit_val_batches=5 \
     model.num_warmup_steps=5 trainer.devices=[7] \
     train_dataloader.batch_size=64 val_dataloader.batch_size=64
   ```
   Clean up `outputs/` and `wandb/` afterward (both gitignored).
3. **GPU etiquette.** Shared 8×A5000 box. Check `nvidia-smi`, pick an unused GPU
   (`trainer.devices=[N]`). Kill only your own tracked PIDs by exact PID — never
   `pkill -f` (blocked by the sandbox as it can hit other users' jobs).
4. **gluonts version seam (affects PR5).** `TimesFMXForecast.forward` returns a plain
   `(B, Q, horizon)` tensor — identical to `MoiraiXForecast`. In THIS venv the
   installed gluonts `QuantileForecastGenerator` unpacks `(outputs,), loc, scale =
   make_predictions(...)`, so `create_predictor().predict()` fails to unpack a plain
   tensor. MoiraiX has the same shape, so the gift-eval env it runs in must use a
   gluonts version whose generator accepts the plain tensor. **PR5: run eval in the
   gift-eval env, not this venv, and verify create_predictor there.** If the format
   truly mismatches, the fix is small (return `((preds,), None, None)` from forward,
   but that would break the 17 direct-forward unit tests — so instead adapt at the
   predictor/eval seam, matching whatever MoiraiX does in gift-eval).

## PR 5 — GIFT-Eval integration (NOT STARTED)
Spec: HANDOFF_TIMESFMX_TRAINING.md lines ~1014–1062.
- Edit `/srv/disk00/ctadler/gift-eval/moiraic_eval/evaluate_worker.py`: add a
  `MODEL_NAME.startswith("timesfmx")` branch building
  `TimesFMXModule.from_pretrained(MODEL_PATH)` + `TimesFMXForecast(...)` +
  `create_predictor(batch_size)`, mirroring the `MoiraiXForecast(` branch. Env knobs
  `TFMX_AR_METHOD` (default naive) and `TFMX_SPH` (single_pass_horizon).
- **The real unknown (budget time):** GIFT-Eval has multivariate datasets; TimesFMX is
  univariate. Follow the moirai2 channel-independent path (forecast each channel
  independently) — find how the worker handles `target_dim` for moirai2 and reuse it;
  if none, flatten channels into the batch inside `TimesFMXForecast.forward`
  ((B,T,C)→(B*C,T,1)→unflatten).
- Verify create_predictor in the gift-eval env first (see gotcha 4).
- Add `slurm/scripts/eval_timesfmx.sh` (copy the uni2ts eval SLURM pattern; 8 workers,
  1 GPU each, `--context-length 4000`), then `merge_results.py`.
- Acceptance: single-dataset smoke (e.g. m4_hourly) yields a finite MASE/CRPS row; full
  55-dataset run merges into `results/<run>/all_results_short.csv`. Score anchors
  (memory `moirai2-reproduction-gap`): official moirai2 small = 0.938 MASE / 0.1096
  CRPS; a first TimesFMX-small run ≤1.3 MASE means the pipeline is sane.

## PR 6 — Tests, parity locks, experiment matrix (NOT STARTED)
Spec: HANDOFF_TIMESFMX_TRAINING.md lines ~1066–1092.
- `tests/test_timesfmx_parity.py`: default-flag TimesFMX at 200M dims loads
  `google/timesfm-2.5-200m-pytorch` weights with `strict=False`, **zero missing
  backbone keys** (only `output_projection_quantiles.*` when the continuous head is
  off). The state-dict superset property is already unit-tested at 200M dims in
  `test_timesfmx_module.py::test_key_parity_with_reference_200m` — extend it to load
  the actual released weights.
- Warm-start equivalence (slow, `--run-slow` — note: pytest here has no `--run-slow`
  flag wired yet; add a `slow` marker or gate on an env var): load google weights,
  run `TimesFMXForecast` naive AR (revin_causal, freeze_stats_in_ar=False,
  single_pass_horizon=None) on a fixed sine, compare to stock
  `TimesFM_2p5_200M_torch.forecast` to float tolerance. Strongest correctness check
  for PR1+PR4.
- `tests/test_timesfmx_transforms.py`: build `_build_transform`, feed a synthetic
  `{"target": np.ndarray, "freq": "H", ...}` entry, assert fields/shapes/dtypes and
  that CPM fills are finite with observed_mask=False.
- Experiment matrix (record in a run log): decoder-baseline vs moiraix_decoder;
  revin_causal vs context_std(+prefix0.3); loss_positions all vs prediction; CPM on/off;
  inference sweep (ar_method × single_pass_horizon × freeze_stats_in_ar) on the best ckpt.

## Loose ends / nits
- `tea_debug.log` at repo root is pre-existing and unrelated — leave it (untracked).
- `distributions.py` is a verbatim uni2ts port; keep it in sync if the upstream changes.
- The 200M config `timesfmx_200m.yaml` uses lr 5e-4; small/parity use 1e-3 per handoff.
