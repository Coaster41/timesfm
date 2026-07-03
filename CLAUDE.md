# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this fork is

Fork of google-research/timesfm (remote: `git@github.com:Coaster41/timesfm.git`). The upstream
repo is **inference-only** for TimesFM 2.5 — there is no from-scratch training code. The goal of
this fork is to add a full pretraining pipeline ("TimesFMX") with the same train- and test-time
levers already built for the MoiraiX family in the sibling repo `/srv/disk00/ctadler/uni2ts`.

**Read `.claude/HANDOFF_TIMESFMX_TRAINING.md` before implementing anything** — it contains the
PR-by-PR implementation plan with near-complete code, and the mapping from every MoiraiX lever
to its TimesFM equivalent.

## Environment Setup

**Confirmed setup (verified 2026-07-03 — this is what actually works; do NOT create a new venv).**

The **shared uni2ts venv is reused**: `/srv/disk00/ctadler/uni2ts/venv/bin/python` is the
interpreter on PATH. Both `uni2ts` and this `timesfm` fork are installed **editable** in it, so
source edits in either repo take effect immediately.

If starting from a clean checkout / the env is broken, reproduce it with:
```shell
# use the uni2ts venv, NOT a fresh uv/.venv
. /srv/disk00/ctadler/uni2ts/venv/bin/activate

# upstream ships a non-editable `timesfm` (v2.0.0) into site-packages; replace it
# with an editable install of THIS repo (--no-deps avoids re-resolving the big dep set):
pip install -e . --no-deps          # run from /srv/disk00/ctadler/timesfm
# sanity: this must resolve to the repo, not site-packages:
python -c "import timesfm.torch.transformer as t; print(t.__file__)"

# uni2ts is already editable in this venv; if not:
# pip install -e '/srv/disk00/ctadler/uni2ts[dev]'

pip install ruff                    # repo lint/format tool (2-space, 88 col)
```

**`.env`** (gitignored) lives at the repo root, copied from `/srv/disk00/ctadler/uni2ts/.env`.
The pretrain data/val_data configs are symlinked from uni2ts and read these vars:
```
GIFT_EVAL_PRETRAIN_PATH=/srv/disk00/ctadler/uni2ts/datasets/giftevalpretrain
LOTSA_V1_PATH=/srv/disk00/ctadler/uni2ts/datasets/giftevalpretrain
GIFT_EVAL_TEST_PATH=/srv/disk00/ctadler/uni2ts/datasets/giftevaltest
```

The training pipeline (module/loss/lightning/forecast/CLI/configs) is implemented under
`src/timesfm/pretrain/` and `cli/`. Progress + remaining work: see
`.claude/HANDOFF_TIMESFMX_PROGRESS.md` (PRs 1–4 done, PRs 5–6 remain).

## Commands

**Run tests:**
```shell
# The flax test (test_model_loading.py) needs `einshape`, which is not installed and
# is intentionally out of scope (flax stack is untouched). Exclude it:
pytest tests/ --ignore=tests/test_model_loading.py   # 87 pass (incl. TimesFMX PRs 1–4)
pytest tests/test_torch_layers.py                    # single file
```

**Train TimesFMX (smoke, one GPU, offline wandb):**
```shell
WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m cli.train -cp conf/pretrain run_name=smoke model=timesfmx_small \
  data=gift_eval_pretrain_moirai2 val_data=gift_eval_test \
  trainer.max_epochs=1 train_dataloader.num_batches_per_epoch=30 \
  model.num_warmup_steps=5 trainer.devices=[7] \
  train_dataloader.batch_size=64 val_dataloader.batch_size=64
# NB: num_warmup_steps must be <= max_epochs*num_batches_per_epoch (override for smokes).
# model configs: timesfmx_small | timesfmx_moirai2_parity | timesfmx_200m.
```

**Format/lint** (2-space indent, 88-col — see `[tool.ruff]` in pyproject.toml; do NOT use black defaults here):
```shell
ruff format src/ tests/
ruff check src/ tests/
```

**Quick inference smoke test:**
```python
import numpy as np, timesfm
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=256, normalize_inputs=True))
point, quantiles = model.forecast(horizon=12, inputs=[np.sin(np.linspace(0, 20, 67))])
```

## System / Compute

- **Hardware:** 8x A5000 GPUs on this node. For short GPU experiments (a couple of minutes),
  check `nvidia-smi` and pick an unused GPU (default to `cuda:7`).
- **Use SLURM for all long-running or multi-GPU jobs.** Partition `datalab.p`, node `markov-2`
  (see `/srv/disk00/ctadler/uni2ts/slurm/scripts/*.sh` for working templates — job header,
  `srun python -u -m cli.train ...`, logs to `slurm/logs/`). Training scripts for this repo
  should live in `slurm/scripts/` here and follow the same pattern.
- **Sibling repos** (all in the workspace):
  - `/srv/disk00/ctadler/uni2ts` — MoiraiX family; the reference implementation for every
    feature being ported here (models under `src/uni2ts/model/moiraix/`, transforms under
    `src/uni2ts/transform/`, Hydra configs under `cli/conf/pretrain/`). Its CLAUDE.md documents
    the moiraix flag system. Reuse its data builders/loader/optim instead of re-implementing.
  - `/srv/disk00/ctadler/gift-eval` — evaluation harness. `moiraic_eval/evaluate_worker.py` is
    the trusted eval worker (reproduces the official Moirai2 leaderboard score; context length
    4000). New TimesFMX models get evaluated by adding a wrapper there.
  - GIFT-Eval test data: `/srv/disk00/ctadler/uni2ts/datasets/giftevaltest`.
- Reference checkpoints (for score anchoring): official `Salesforce/moirai-2.0-R-small`
  ≈ 0.938 MASE / 0.1096 CRPS geo-mean on the 55-dataset GIFT-Eval short split.

## Architecture Overview

### Package layout

- `src/timesfm/` — the live TimesFM 2.5 package (`pip install timesfm`).
  - `configs.py` — frozen dataclass configs: `ForecastConfig` (inference flags),
    `ResidualBlockConfig`, `TransformerConfig`, `StackedTransformersConfig`.
  - `timesfm_2p5/timesfm_2p5_base.py` — framework-agnostic model definition
    (`TimesFM_2p5_200M_Definition`) + abstract `TimesFM_2p5` (checkpoint loading, `forecast()`
    batching, covariates via XReg).
  - `timesfm_2p5/timesfm_2p5_torch.py` — `TimesFM_2p5_200M_torch_module` (the nn.Module:
    tokenizer → 20 transformer layers → point + quantile heads, `decode()` = prefill + AR loop)
    and `TimesFM_2p5_200M_torch` (HF-hub wrapper, `compile()` builds the batched decode fn with
    all inference flags).
  - `torch/` — layers: `transformer.py` (`Transformer`, `MultiHeadAttention` w/ RoPE, qk-norm,
    per-dim scale, fused qkv, `make_attn_mask`, `DecodeCache`), `dense.py` (`ResidualBlock`,
    `RandomFourierFeatures`), `normalization.py` (RMSNorm), `util.py`
    (`update_running_stats`, `revin`, `DecodeCache`).
  - `flax/` + `timesfm_2p5/timesfm_2p5_flax.py` — JAX mirror of the torch stack (keep in sync
    only if you touch shared semantics; training work is torch-only).
- `v1/` — archived TimesFM 1.0/2.0 (PAX + torch `patched_decoder.py`, finetuning examples,
  LoRA adapters). Reference-only; do not extend. Its `pytorch_patched_decoder.py` contains the
  only public TimesFM training-style loss wiring (MSE on mean + quantile loss).
- `timesfm-forecasting/` — the shipped Agent Skill (SKILL.md + example scripts). Not library code.
- `tests/` — unit tests for the 2.5 torch stack.

### TimesFM 2.5 model essentials (needed to modify anything)

- **Decoder-only, univariate, patched.** Input patch `p=32`, output patch `o=128` → each
  position predicts `o/p = 4` future patches (multi-token prediction with 4 tokens, in MoiraiX
  vocabulary `num_predict_token=4`, `predict_next=True`).
- 20 layers, d_model 1280, 16 heads, RoPE, RMSNorm everywhere, qk-norm, per-dim scale
  (softplus-scaled query, replaces 1/sqrt(d) — `F.scaled_dot_product_attention` is called with
  `scale=1.0`), SwiGLU-less plain FFN with SiLU, fused qkv. ~200M params.
- **Tokenizer input is `concat([values, mask], dim=-1)`** (64 → 1280 ResidualBlock): missing /
  padded values are communicated in-band, no learned mask token.
- **Heads:** `output_projection_point` emits `o × 10` per position (index 0 = mean, 1..9 =
  quantiles 0.1..0.9); `output_projection_quantiles` emits `1024 × 10` (long-horizon
  "continuous quantile" head, read at the last context position only).
- **Normalization is causal per-patch revin:** `update_running_stats` accumulates mean/std
  patch-by-patch over the context; each patch is normalized by the running stats up to and
  including itself; outputs are denormalized with the same stats (`revin(..., reverse=True)`).
  During AR decode the committed forecasts update the running stats.
- **Attention masking:** `make_attn_mask` = causal AND `kv_index >= num_masked` where
  `num_masked` counts *leading* masked patches (left padding). Padding is LEFT-side at
  inference. `DecodeCache` carries `next_index`/`num_masked` so RoPE positions are
  pad-invariant (`position = index + next_index - num_masked`).
- **AR decode** (`decode()`): prefill full context → take last position's `o=128` steps,
  feed back the point forecast at `decode_index=5` (the median head), 4 patches at a time,
  updating running stats each patch.
- **Inference flags** (`ForecastConfig` / `compile()`): `normalize_inputs`,
  `force_flip_invariance` (average with sign-flipped pass), `infer_is_positive`,
  `fix_quantile_crossing`, `use_continuous_quantile_head`, `return_backcast`.

### Conventions

- 2-space indentation (ruff), 88 columns. Match this in all new code — it differs from uni2ts
  (black, 4-space).
- Checkpoints are safetensors via `PyTorchModelHubMixin` (`model.safetensors` +
  `config.json`); keep new module state-dict keys backward-compatible with the released
  google checkpoint when flags are at their TimesFM-2.5 defaults (same trick as
  MoiraiX's conditional `mask_encoding`).
- The TimesFMX training code lives in `src/timesfm/pretrain/` (`module.py`, `loss.py`,
  `lightning.py`, `forecast.py`, `distributions.py`, `data.py`), Hydra CLI in `cli/`, configs
  in `cli/conf/pretrain/`, SLURM scripts in `slurm/scripts/` — mirroring the uni2ts layout.
  Univariate training uses `data.ResilientDataset` to survive short-series draws on the mixed
  corpus. PRs 1–4 are done; PRs 5 (GIFT-Eval) and 6 (parity/warm-start) remain — see
  `.claude/HANDOFF_TIMESFMX_PROGRESS.md`.
