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

Note - env setup is not yet confirmed timesfm has already been pip installed (not from source or editable) so it may need to be uninstalled first before an editable timesfm one is setup. Also reuse /srv/disk00/ctadler/uni2ts/venv/bin/python virtual environment. There may be some pip version issues that can be ignored. Once python environment has been setup update this file.


This setup may be incorrect:  
```shell
# uv-based (upstream convention)
uv venv && source .venv/bin/activate
uv pip install -e .[torch]
# For the training pipeline (data builders, loss/scheduler, Lightning, Hydra):
uv pip install -e '/srv/disk00/ctadler/uni2ts[dev]'
touch .env   # LOTSA_V1_PATH, CUSTOM_DATA_PATH as in uni2ts (data configs read these)
```

## Commands

**Run tests:**
```shell
pytest tests/                      # TimesFM 2.5 tests (torch layers, configs, model loading)
pytest tests/test_torch_layers.py  # single file
pytest v1/tests/                   # archived v1/v2 tests (usually not needed)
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
- Training code being added by the handoff lives in `src/timesfm/pretrain/` (new), Hydra CLI in
  `cli/`, configs in `cli/conf/`, SLURM scripts in `slurm/scripts/` — mirroring uni2ts layout.
