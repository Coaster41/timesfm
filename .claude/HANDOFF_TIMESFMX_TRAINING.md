# HANDOFF: TimesFMX — training TimesFM-style models from scratch with the MoiraiX levers

**Audience:** a fresh Claude Code session working in `/srv/disk00/ctadler/timesfm`.
**Author context:** written 2026-07-02 after a full read of both repos.
**Goal:** be able to pretrain TimesFM-architecture models with the *same experimental levers*
(train-time and test-time) that exist for the MoiraiX family in `/srv/disk00/ctadler/uni2ts`,
so architecture families can be compared apples-to-apples on GIFT-Eval.

The code below is written to be ~90% complete. Your job per PR: create the files, wire the
imports, fix the small details, and run the listed acceptance tests. Where a snippet says
"port verbatim from uni2ts `<path>`", copy that code and apply only the listed edits.

**Style note:** this repo uses **2-space indentation, 88 cols (ruff)** — not black/4-space like
uni2ts. Reformat anything you copy.

---

## 0. Background: the two architectures

| | MoiraiX (uni2ts) | TimesFM 2.5 (this repo) |
|---|---|---|
| Input layout | **Packed** multi-series/multi-variate sequences (`sample_id`/`variate_id`/`time_id`), any-of-N patch sizes | **Dense** univariate `(batch, context)` with left padding, fixed patch 32 |
| Attention | configurable causal/bidirectional, GQA, RoPE (partial), binary variate attn bias | causal only, MHA, full RoPE, qk-norm, per-dim scale (`scale=1.0` in SDPA), fused qkv |
| Normalization | one `(loc, scale)` per (sample, variate) from context patches (`PackedStdScaler`) | **causal running stats per patch** (`update_running_stats` + `revin`); AR commits update stats |
| Tokenizer | `ResidualBlock([scaled values ⊕ observed_mask])`, optional learned mask token | `ResidualBlock([normed values ⊕ mask])`, `True`=missing/pad, no mask token |
| Output head | `num_predict_token × 9 quantiles × patch` per position | `output_patch_len(128) × 10` per position (**index 0 = mean**, 1–9 = q0.1..0.9) + separate 1024-step "continuous quantile" head read at last context position |
| Objective | configurable (`predict_next`, MTP quantile loss, masked positions only) | (paper) next-token MTP on all positions; **no public training code** |
| AR decode | naive / branch / trajectory, KV cache | naive only (median feedback, `decode_index=5`), KV cache (`DecodeCache`) |

Key insight that shapes this whole plan: **TimesFM's native training objective is exactly
MoiraiX's `causal=True, mask_inputs=False, predict_next=True, num_predict_token=4` corner**
of the flag space, with two real differences: (1) per-position causal revin normalization
instead of one context-level (loc, scale), and (2) loss on *all* positions instead of only the
prediction window. Both become levers below.

---

## 1. Inventory: every MoiraiX lever to port (with source-of-truth file pointers)

### 1a. Module flags — `uni2ts/src/uni2ts/model/moiraix/module.py`

| Lever | Meaning | TimesFM port |
|---|---|---|
| `causal: bool` | causal vs bidirectional attention | new flag; TimesFM is hardwired causal via `make_attn_mask` (`torch/transformer.py:32`) — parameterize |
| `mask_inputs: bool` | replace prediction-window tokens with learned `mask_encoding` embedding (BERT-style); flag also gates the embedding's existence so state-dict keys stay checkpoint-compatible | same trick: only create `nn.Embedding(1, d_model)` when True; default False keeps google-checkpoint key parity |
| `predict_next: bool` | next-token (loss shifts targets +1) vs current-token reconstruction; single source of truth read by loss/val/forecaster | same flag; loss `shift` coerced to it (see `moiraix/pretrain.py:130-138`) |
| `num_predict_token: int` | patches predicted per position | ≡ `output_patch_len // input_patch_len` (TimesFM: 128//32 = 4); make configurable |
| `scaling` / `min_scale` | std scaler on/off | subsumed by `norm_mode` (below) |
| `train_scale_full_observed: bool` | scaler may peek at prediction window **during training only** | same, applied to whichever norm mode is active |
| `scale_prefix_ratio: float\|None` | scaler stats restricted to first X% of the timeline (Moirai2-paper instance-norm; FIX D) | same, at patch granularity |
| quantile head (9 levels) | out_proj emits `npt × 9 × patch` | keep TimesFM layout `(o=npt·p) × H` with `H = 1(mean) + 9`; `predict_mean` flag controls the mean head |

New TimesFM-specific lever: `norm_mode: "revin_causal" | "context_std" | "none"` —
`revin_causal` is TimesFM's per-patch running stats; `context_std` is Moirai-style one
(loc, scale) per series (this is where `scale_prefix_ratio`/`train_scale_full_observed` bite
hardest); `none` for ablation.

### 1b. Pretrain (Lightning) levers — `uni2ts/src/uni2ts/model/moiraix/pretrain.py`

| Lever | Meaning |
|---|---|
| `min_mask_ratio` / `max_mask_ratio` | `MaskedPrediction`: fraction of trailing patches marked as prediction window (per-sample uniform draw) |
| `cpm_c_mask_max`, `cpm_p_mask_max` | `ContiguousPatchMasking` (TiRex App. D.3): hide contiguous context chunks — values filled with observed-mean, `observed_mask=False` (`transform/task.py:156`) |
| `cpm_pred_c_mask_max`, `cpm_pred_p_mask_max`, `cpm_pred_p_fixed` | `ContiguousPatchPrediction`: scattered context patches become *prediction targets* (`prediction_mask=True`, observed untouched). `p_fixed` bypasses the U(0,p) draw → Moirai2's 50% iid patch masking is `c=1, p_fixed=0.5` (FIX C) (`transform/task.py:202`) |
| `zscore_filter_prefix_ratio/threshold/max_frac_exceed` | `ZScoreSampleFilter`: reject crops whose latter segment deviates from first-30% stats (FIX E); raises → dataset redraws; per-worker circuit breaker after 10 consecutive rejects (`transform/task.py:49`) |
| `val_*` overrides for all the above | deterministic honest val masking while train masking is randomized |
| `loss_func = PackedQuantileMTPLoss(shift)` | multi-token quantile (pinball) MAE; boundary-safe unfold windows (`loss/packed/quantile.py:60`) |
| `val_metric = PackedNMAELoss` (+ `_extract_next_step_forecast`) | median one-step forecast aligned per objective (`pretrain.py:199-251`) |
| optimizer | AdamW, betas (0.9, 0.98), eps 1e-6, decay/no-decay param split, cosine-with-restarts + linear warmup (`uni2ts.optim.get_scheduler`) |
| data mixture | weighted GIFT-Eval/LOTSA + Chronos TSMixup/KernelSynth at controlled synthetic share (`cli/conf/pretrain/data/gift_eval_pretrain_moirai2*.yaml` — the p10/p45 files sweep synthetic ratio; header of the p10 file documents the weight math) |

New TimesFM-relevant lever: `loss_positions: "prediction" | "all"` — Moirai2 trains only on
the masked suffix; TimesFM/GPT trains every position. With `causal=True, predict_next=True`
both are valid; expose it.

### 1c. Test-time levers — `uni2ts/src/uni2ts/model/moiraix/forecast.py`

| Lever | Meaning | TimesFM port |
|---|---|---|
| `ar_method=None/"naive"/"branch"/"trajectory"` | parallel one-shot / median feedback / per-quantile branch + re-quantile merge / Monte-Carlo trajectories | naive ≡ TimesFM's existing `decode()` (aridx median feedback). branch & trajectory are new |
| `ar_num_trajectories`, `ar_u_scheme` (`iid/stratified/antithetic/quantile/median`) | trajectory sampling config (`forecast.py:1059-1091`) | port as-is |
| `QuantileKnotDistribution` (gaussian/linear tails) | fits quantile knots, `ppf(u)` sampling (`uni2ts/src/uni2ts/module/distributions.py`) | port file verbatim (it is pure torch) |
| `single_pass_horizon` | time steps committed by the first forward pass before AR starts; `-1` = single pass only; `None` = model default | TimesFM default ≡ `o=128` steps; lever = commit `k ≤ 4` patches per pass |
| `use_cache` | KV-cache context during AR | TimesFM already has `DecodeCache`; keep, add cache expansion for branch/trajectory |
| `update_context_in_ar` | whether AR commits update normalization stats | TimesFM natively updates running stats each committed patch; expose `freeze_stats_in_ar` |
| `ar_num_patches` | patches committed per resweep step (current-token path) | needed for `causal=False` models (PR 4) |
| current-token resweep AR | bidirectional models re-run the full forward each AR step, reading predictions at masked slots | port simplified univariate version of `_forecast_current_token` |

TimesFM's own inference flags (`ForecastConfig`) are kept and stack on top:
`normalize_inputs`, `force_flip_invariance`, `infer_is_positive`, `fix_quantile_crossing`,
`use_continuous_quantile_head`, `return_backcast`.

---

## 2. Design decisions (already made — do not relitigate)

1. **Reuse uni2ts for everything that is not the model.** uni2ts is installed editable next to
   this repo (`uv pip install -e '/srv/disk00/ctadler/uni2ts[dev]'`). We import its dataset
   builders, transforms, `DataLoader`/`PadCollate`, `get_scheduler`, packed-loss base classes
   and callbacks. Only the model module, the dense loss, the Lightning wrapper, the forecaster
   and configs live in this repo.
2. **Dense rows, not packing.** One univariate series per batch row via
   `uni2ts.data.loader.PadCollate` (right-pads, emits `sample_id` = 1 for real / 0 for pad —
   already implemented, see `uni2ts/src/uni2ts/data/loader.py:55`). TimesFM's causal revin
   cannot span packed boundaries cheaply; packing is a future-work item.
   Consequence: at *train* time padding is on the RIGHT (pads masked out of attention & loss;
   RoPE uses `time_id` so real tokens start at position 0). At *inference* time we keep
   TimesFM's LEFT padding convention — positions are pad-invariant in both cases, so one
   checkpoint serves both. Do not "fix" this asymmetry.
3. **The training batch contract is the MoiraiX batch contract** (`target(B,S,p)`,
   `observed_mask(B,S,p)`, `sample_id(B,S)`, `time_id(B,S)`, `variate_id(B,S)` (always 0,
   univariate), `prediction_mask(B,S)`). This lets us reuse the *entire proven transform
   chain* from `MoiraiXPretrain._build_transform` unchanged (just `max_dim=1`).
4. **Keep google-checkpoint weight-key parity at default flags.** New module names its
   submodules `tokenizer`, `stacked_xf`, `output_projection_point`,
   `output_projection_quantiles` exactly like `TimesFM_2p5_200M_torch_module`, and the
   `mask_encoding` embedding only exists when `mask_inputs=True`. A parity unit test locks
   this in (PR 6). This lets you warm-start from `google/timesfm-2.5-200m-pytorch`.
5. **Head layout is TimesFM's** — per position `(o, H)` with `o = npt·p`, `H = predict_mean +
   len(quantiles)` (default `4·32, 10`), *not* MoiraiX's `(npt, Q, p)`. The loss and the
   forecaster below are written for this layout.
6. New training code lives in `src/timesfm/pretrain/` (module.py, loss.py, lightning.py,
   forecast.py, distributions.py), CLI in `cli/`, configs in `cli/conf/`, SLURM scripts in
   `slurm/scripts/`.

---

## PR 1 — Trainable module: `TimesFMXModule` (+ minimal layer patches)

**Files:** `src/timesfm/pretrain/__init__.py`, `src/timesfm/pretrain/module.py`;
edits to `src/timesfm/torch/transformer.py`.

### 1.1 Layer patches (`src/timesfm/torch/transformer.py`)

Two additive, backward-compatible parameters:

```python
# make_attn_mask: add `causal` flag (default True keeps all current callers identical)
def make_attn_mask(query_length, num_all_masked_kv, query_index_offset=None,
                   kv_length=0, causal=True):
  ...
  cond = kv_index >= num_all_masked_kv[:, None, None, None]
  if causal:
    cond = torch.logical_and(q_index >= kv_index, cond)
  return cond
```

```python
# MultiHeadAttention.forward: accept a fully-formed mask and explicit RoPE positions
def forward(self, inputs_q, *, decode_cache=None, patch_mask=None,
            attn_mask=None, positions=None):
  ...
  if self.use_rotary_position_embeddings:
    if positions is None:
      positions = (torch.arange(n_patches, device=inputs_q.device)[None, :]
                   + next_index[:, None] - num_masked[:, None])
    query = self.rotary_position_embedding(query, positions)
    key = self.rotary_position_embedding(key, positions)
  ...
  if attn_mask is None:
    attn_mask = make_attn_mask(...)   # existing logic, unchanged
  # else: use caller-provided (B, 1, S, S) boolean mask directly
```

`Transformer.forward` gains and passes through the same two kwargs (`attn_mask`,
`positions`). Existing inference paths pass neither → behavior identical (tests in
`tests/test_torch_layers.py` must keep passing).

### 1.2 The module (`src/timesfm/pretrain/module.py`)

```python
"""Trainable TimesFM-style module with MoiraiX behavioral levers ("TimesFMX")."""

import math
from typing import Optional

import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from .. import configs
from ..torch import dense, transformer, util


class TimesFMXModule(nn.Module, PyTorchModelHubMixin):
  """TimesFM 2.5 backbone, trainable, with orthogonal behavioral flags.

  Flags (serialized to config.json via the hub mixin; see MoiraiXModule for the
  reference semantics):
    causal:        causal vs bidirectional attention.
    mask_inputs:   replace prediction-window tokens with a learned embedding
                   (embedding only exists when True -> checkpoint key parity).
    predict_next:  next-token objective (loss shifts +1) vs current-token.
    num_predict_token: patches predicted per position (output_patch_len // patch).
    predict_mean:  prepend a mean head at index 0 (TimesFM layout).
    norm_mode:     "revin_causal" (TimesFM per-patch running stats) |
                   "context_std" (Moirai one loc/scale per row) | "none".
    train_scale_full_observed: stats may include prediction window, training only.
    scale_prefix_ratio: stats restricted to first X of each row's valid patches.
  """

  def __init__(
    self,
    patch_size: int = 32,
    num_predict_token: int = 4,
    max_seq_len: int = 512,             # in patches; PadCollate max_length
    d_model: int = 1280,
    d_ff: int = 1280,
    num_layers: int = 20,
    num_heads: int = 16,
    quantile_levels: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    predict_mean: bool = True,
    output_quantile_len: int = 1024,
    use_continuous_quantile_head: bool = False,   # create + train the os-head
    causal: bool = True,
    mask_inputs: bool = False,
    predict_next: bool = True,
    norm_mode: str = "revin_causal",
    train_scale_full_observed: bool = False,
    scale_prefix_ratio: Optional[float] = None,
    min_scale: float = 1e-5,
  ):
    super().__init__()
    assert norm_mode in ("revin_causal", "context_std", "none")
    self.patch_size = patch_size
    self.num_predict_token = num_predict_token
    self.max_seq_len = max_seq_len
    self.quantile_levels = tuple(quantile_levels)
    self.num_quantiles = len(quantile_levels)
    self.predict_mean = predict_mean
    self.num_heads_out = self.num_quantiles + int(predict_mean)   # H
    self.o = num_predict_token * patch_size
    self.causal = causal
    self.mask_inputs = mask_inputs
    self.predict_next = predict_next
    self.norm_mode = norm_mode
    self.train_scale_full_observed = train_scale_full_observed
    self.scale_prefix_ratio = scale_prefix_ratio
    self.min_scale = min_scale
    self.use_continuous_quantile_head = use_continuous_quantile_head

    xf_cfg = configs.TransformerConfig(
      model_dims=d_model, hidden_dims=d_ff, num_heads=num_heads,
      attention_norm="rms", feedforward_norm="rms", qk_norm="rms",
      use_bias=False, use_rotary_position_embeddings=True,
      ff_activation="swish", fuse_qkv=True,
    )
    # NB: submodule names match TimesFM_2p5_200M_torch_module for key parity.
    self.tokenizer = dense.ResidualBlock(configs.ResidualBlockConfig(
      input_dims=2 * patch_size, hidden_dims=d_model, output_dims=d_model,
      use_bias=True, activation="swish"))
    self.stacked_xf = nn.ModuleList(
      [transformer.Transformer(xf_cfg) for _ in range(num_layers)])
    self.output_projection_point = dense.ResidualBlock(configs.ResidualBlockConfig(
      input_dims=d_model, hidden_dims=d_model,
      output_dims=self.o * self.num_heads_out, use_bias=False, activation="swish"))
    if use_continuous_quantile_head:
      self.output_projection_quantiles = dense.ResidualBlock(
        configs.ResidualBlockConfig(
          input_dims=d_model, hidden_dims=d_model,
          output_dims=output_quantile_len * self.num_heads_out,
          use_bias=False, activation="swish"))
    if mask_inputs:
      self.mask_encoding = nn.Embedding(1, d_model)

  # ---------------- normalization ----------------
  def _stats_mask(self, observed_mask, sample_id, time_id, prediction_mask):
    """(B,S,p) bool: which entries may inform the normalization statistics."""
    stats_obs = observed_mask & (sample_id > 0).unsqueeze(-1)
    if not (self.train_scale_full_observed and self.training):
      stats_obs = stats_obs & ~prediction_mask.unsqueeze(-1)
    if self.scale_prefix_ratio is not None:
      row_len = (sample_id > 0).sum(-1, keepdim=True)              # (B,1)
      cutoff = torch.ceil(row_len * self.scale_prefix_ratio).clamp(min=1)
      stats_obs = stats_obs & (time_id < cutoff).unsqueeze(-1)
    return stats_obs

  def _compute_loc_scale(self, target, stats_obs):
    """Returns per-position (loc, scale), each (B, S, 1)."""
    B, S, p = target.shape
    if self.norm_mode == "none":
      return (torch.zeros(B, S, 1, device=target.device),
              torch.ones(B, S, 1, device=target.device))
    if self.norm_mode == "context_std":
      obs = stats_obs.to(target.dtype)
      n = obs.sum(dim=(-1, -2)).clamp(min=1.0)                     # (B,)
      mu = (target * obs).sum(dim=(-1, -2)) / n
      var = (((target - mu[:, None, None]) ** 2) * obs).sum(dim=(-1, -2)) / n
      sigma = var.sqrt().clamp(min=self.min_scale)
      return (mu[:, None, None].expand(B, S, 1).contiguous(),
              sigma[:, None, None].expand(B, S, 1).contiguous())
    # revin_causal: TimesFM running stats, prediction/pad/missing excluded.
    n = torch.zeros(B, device=target.device)
    mu = torch.zeros(B, device=target.device)
    sigma = torch.zeros(B, device=target.device)
    locs, scales = [], []
    for i in range(S):
      (n, mu, sigma), _ = util.update_running_stats(
        n, mu, sigma, target[:, i], ~stats_obs[:, i])
      locs.append(mu)
      scales.append(sigma)
    loc = torch.stack(locs, dim=1).unsqueeze(-1)
    scale = torch.stack(scales, dim=1).unsqueeze(-1).clamp(min=self.min_scale)
    return loc, scale

  # ---------------- forward (training / dense) ----------------
  def forward(self, target, observed_mask, sample_id, time_id, variate_id,
              prediction_mask, stats_prediction_mask=None):
    """MoiraiX batch contract in; returns (preds, target, loc, scale).

    preds: (B, S, o * H) in position-normalized space, TimesFM (o, H) layout.
    loc/scale: (B, S, 1) per-position stats (constant per row for context_std).
    stats_prediction_mask: optional override used ONLY by the normalization
      stats (PR 4's freeze_stats_in_ar lever); defaults to prediction_mask.
    """
    B, S, p = target.shape
    stats_obs = self._stats_mask(
      observed_mask, sample_id, time_id,
      prediction_mask if stats_prediction_mask is None else stats_prediction_mask)
    loc, scale = self._compute_loc_scale(target, stats_obs)

    scaled = (target - loc) / scale
    masks = ~observed_mask | (sample_id == 0).unsqueeze(-1)        # True = invalid
    scaled = torch.where(masks, 0.0, scaled)                       # TimesFM convention
    tok_in = torch.cat([scaled, masks.to(scaled.dtype)], dim=-1)
    h = self.tokenizer(tok_in)
    if self.mask_inputs:
      h = torch.where(prediction_mask.unsqueeze(-1), self.mask_encoding.weight, h)

    valid = sample_id > 0                                          # (B,S)
    attn = valid[:, None, None, :] & valid[:, None, :, None]
    if self.causal:
      idx = torch.arange(S, device=target.device)
      attn = attn & (idx[None, None, :, None] >= idx[None, None, None, :])
    for layer in self.stacked_xf:
      h, _ = layer(h, patch_mask=~valid, attn_mask=attn, positions=time_id)

    preds = self.output_projection_point(h)                       # (B,S,o*H)
    return preds, target, loc, scale
```

Notes / details for the implementer:
- `patch_mask=~valid` is still passed so the decode-cache bookkeeping stays consistent if a
  cache is ever threaded through; with `attn_mask` provided it is not used for masking.
- The `revin_causal` python loop over S is the same pattern the stock `decode()` uses; it is
  fine at S≤512 but if it profiles hot, vectorize with cumulative sums
  (`n_t = cumsum(count)`, `mu_t = cumsum(sum)/n_t`, `var` via cumsum of squares — exact, no
  loop). Do this only if needed.
- `use_continuous_quantile_head=False` for pretraining runs; when True the Lightning module
  adds the long-horizon pinball term (PR 3, optional item).
- Delete the placeholder `if self.mask_inputs is False and True:` block — it is a writing
  artifact, not intended code.

### 1.3 `src/timesfm/pretrain/__init__.py`

```python
from .module import TimesFMXModule
# extended in later PRs:
# from .lightning import TimesFMXPretrain
# from .forecast import TimesFMXForecast
```

### Acceptance (PR 1)
- `pytest tests/` still green (layer patches are backward compatible).
- New test (add now, `tests/test_timesfmx_module.py`):
  - default-flag `TimesFMXModule(d_model=1280, d_ff=1280, num_layers=20, num_heads=16).state_dict().keys()`
    ⊇ `TimesFM_2p5_200M_torch_module().state_dict().keys()` minus
    `output_projection_quantiles.*` (equal when `use_continuous_quantile_head=True`).
  - forward shape check on random input for all 8 combinations of
    `causal × mask_inputs × predict_next`, both norm modes.
  - `context_std` with `scale_prefix_ratio=0.3`: manually verify stats exclude entries with
    `time_id >= ceil(0.3 * row_len)`.

---

## PR 2 — Dense multi-token quantile loss + val metric

**Files:** `src/timesfm/pretrain/loss.py`, `tests/test_timesfmx_loss.py`.

This is the dense-tensor analog of `PackedQuantileMTPLoss`
(`uni2ts/src/uni2ts/loss/packed/quantile.py:60`). Differences: (a) TimesFM `(o, H)` head
layout with optional mean head at index 0; (b) no packed-boundary `same_id` guard needed —
one series per row; pad boundaries are handled by `sample_id==0`; (c) per-position loc/scale
so `revin_causal` targets are normalized in the *source position's* space; (d) the
`loss_positions` lever.

```python
"""Dense multi-token quantile loss for TimesFMX."""

import torch
from torch import nn


class QuantileMTPLoss(nn.Module):
  """Pinball loss over npt future patches per position, TimesFM head layout.

  pred:   (B, S, o*H) with o = npt*p; H = int(predict_mean) + Q; head axis fastest
          (matches reshape(B, S, o, H) like TimesFM decode()).
  target: (B, S, p) RAW (unnormalized) values.
  loc/scale: (B, S, 1) per-position stats from the module; targets are
          normalized with the SOURCE position's stats so the loss space matches
          the prediction space for both norm modes.
  shift:  True -> position t predicts patches t+1..t+npt (next-token);
          False -> t..t+npt-1 (current-token). Must equal module.predict_next.
  loss_positions: "prediction" -> only windows whose source position is a
          prediction-mask position contribute (Moirai2-style);
          "all" -> every valid position contributes (TimesFM/GPT-style).
  mean_head: "mae" | "mse" | None - loss on head index 0 when predict_mean.
  """

  def __init__(self, quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
               predict_mean=True, shift=True, loss_positions="prediction",
               mean_head="mae", mean_head_weight=1.0):
    super().__init__()
    assert loss_positions in ("prediction", "all")
    self.quantile_levels = tuple(quantile_levels)
    self.predict_mean = predict_mean
    self.shift = shift
    self.loss_positions = loss_positions
    self.mean_head = mean_head
    self.mean_head_weight = mean_head_weight

  def forward(self, pred, target, loc, scale, prediction_mask, observed_mask,
              sample_id, **_):
    B, S, p = target.shape
    Q = len(self.quantile_levels)
    H = Q + int(self.predict_mean)
    o = pred.shape[-1] // H
    npt = o // p

    pred = pred.reshape(B, S, o, H)                       # (B,S,o,H)

    # Rolling windows of npt consecutive patches, flattened to o steps.
    # unfold(-2) on (B,S,p) -> (B, S-npt+1, p, npt); transpose to step order.
    win = target.unfold(-2, npt, 1)                       # (B,S',p,npt)
    win = win.permute(0, 1, 3, 2).reshape(B, -1, o)       # (B,S',o)
    obs_win = observed_mask.unfold(-2, npt, 1)
    obs_win = obs_win.permute(0, 1, 3, 2).reshape(B, -1, o)
    valid = (sample_id > 0)
    valid_win = valid.unfold(-1, npt, 1).all(dim=-1)      # (B,S') window fully real

    if self.shift:
      pred = pred[:, :-npt]                               # sources 0..S-npt-1
      loc_src, scale_src = loc[:, :-npt], scale[:, :-npt]
      src_pm = prediction_mask[:, :-npt]
      src_valid = valid[:, :-npt]
      win, obs_win, valid_win = win[:, 1:], obs_win[:, 1:], valid_win[:, 1:]
    else:
      Sp = win.shape[1]
      pred = pred[:, :Sp]
      loc_src, scale_src = loc[:, :Sp], scale[:, :Sp]
      src_pm = prediction_mask[:, :Sp]
      src_valid = valid[:, :Sp]

    win = (win - loc_src) / scale_src                     # source-position space

    mask = obs_win & valid_win.unsqueeze(-1) & src_valid.unsqueeze(-1)
    if self.loss_positions == "prediction":
      mask = mask & src_pm.unsqueeze(-1)
    mask = mask.to(pred.dtype)                            # (B,S',o)

    q0 = int(self.predict_mean)
    qpred = pred[..., q0:]                                # (B,S',o,Q)
    ql = torch.tensor(self.quantile_levels, device=pred.device,
                      dtype=pred.dtype).view(1, 1, 1, Q)
    err = win.unsqueeze(-1) - qpred
    pinball = torch.maximum(ql * err, (ql - 1.0) * err)   # (B,S',o,Q)
    loss = pinball.mean(dim=-1)                           # avg over quantiles
    if self.predict_mean and self.mean_head is not None:
      merr = win - pred[..., 0]
      mloss = merr.abs() if self.mean_head == "mae" else merr.pow(2)
      loss = loss + self.mean_head_weight * mloss

    total = (loss * mask).sum()
    denom = mask.sum().clamp(min=1.0)
    return total / denom


class NMAEMetric(nn.Module):
  """Median-head one-step NMAE on the prediction window (val metric).

  Mirrors MoiraiXPretrain._extract_next_step_forecast + PackedNMAELoss: slice
  the FIRST predicted patch's median head, align (+1 if shift), and compute
  sum|err| / sum|target| over prediction-mask positions.
  """

  def __init__(self, quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
               predict_mean=True, shift=True):
    super().__init__()
    self.q = tuple(quantile_levels)
    self.predict_mean = predict_mean
    self.shift = shift

  def forward(self, pred, target, loc, scale, prediction_mask, observed_mask,
              sample_id, **_):
    B, S, p = target.shape
    Q = len(self.q)
    H = Q + int(self.predict_mean)
    o = pred.shape[-1] // H
    med = int(self.predict_mean) + min(range(Q), key=lambda i: abs(self.q[i] - 0.5))
    pred = pred.reshape(B, S, o, H)[..., :p, med]         # first patch, median head
    scaled_tgt = (target - loc) / scale
    if self.shift:
      pred, scaled_tgt = pred[:, :-1], scaled_tgt[:, 1:]
      pm = prediction_mask[:, 1:] & (sample_id[:, 1:] > 0)
      om = observed_mask[:, 1:]
    else:
      pm = prediction_mask & (sample_id > 0)
      om = observed_mask
    m = (pm.unsqueeze(-1) & om).to(pred.dtype)
    return ((pred - scaled_tgt).abs() * m).sum() / (
      (scaled_tgt.abs() * m).sum().clamp(min=1e-8))
```

Subtleties the implementer must preserve:
- **Window/step ordering:** `unfold` puts the window axis last; the
  `permute(0,1,3,2).reshape(...,o)` produces `[patch t(+1) steps..., patch t+1 steps...]` —
  i.e. chronological o steps. Add a unit test with `p=2, npt=2` and integer sequences
  asserting exact window contents (see the analogous packed tests in
  `uni2ts/test/loss/test_mtp_loss.py` for the style).
- **Pad windows:** `valid_win.all(-1)` drops any window touching the right pad. The packed
  version's `same_id` unfold guard (`quantile.py:150-166`) keeps *partial* windows; dropping
  whole windows here is acceptable (pad is only at row end) and much simpler — but note it in
  the docstring.
- With `revin_causal`, `scale_src` at early positions can equal `min_scale` when nothing is
  observed yet; those windows are masked anyway when `loss_positions="prediction"`, and with
  `"all"` they get `src_valid` masking only — verify no NaN/inf on an all-pad row.

### Acceptance (PR 2)
- New unit tests: exact-value pinball on a hand example; shift alignment (npt=2, p=1);
  pad-boundary exclusion (port both tests from `uni2ts/test/loss/test_mtp_loss.py`,
  adapting sample_id semantics: 1/0 instead of packed ids); `loss_positions="all"` vs
  `"prediction"` on a crafted mask.

---

## PR 3 — Data pipeline, Lightning module, Hydra CLI, SLURM

**Files:** `src/timesfm/pretrain/lightning.py`, `cli/train.py`, `cli/conf/pretrain/*`,
`slurm/scripts/train_timesfmx.sh`.

### 3.1 `TimesFMXPretrain` (`src/timesfm/pretrain/lightning.py`)

This is a port of `MoiraiXPretrain` (`uni2ts/src/uni2ts/model/moiraix/pretrain.py`) — copy
that file and apply the following edits (the transform chain and optimizer skeleton carry
over almost verbatim):

1. **Imports**: transforms and scheduler come from uni2ts:
   ```python
   import lightning as L
   from uni2ts.optim import SchedulerType, get_scheduler
   from uni2ts.transform import (
     AddObservedMask, AddTimeIndex, AddVariateIndex, CausalMeanImputation,
     ContiguousPatchMasking, ContiguousPatchPrediction, DefaultPatchSizeConstraints,
     ExtendMask, FlatPackCollection, FlatPackFields, GetPatchSize, Identity,
     ImputeTimeSeries, MaskedPrediction, PackFields, PatchCrop, Patchify,
     SampleDimension, SelectFields, Transformation, ZScoreSampleFilter,
   )
   from .loss import NMAEMetric, QuantileMTPLoss
   from .module import TimesFMXModule
   ```
2. **Class attrs** unchanged (`seq_fields`, `pad_func_map` identical — the CLI reads them via
   `${cls_getattr:...}`).
3. **`__init__` hparams**: same lever set as MoiraiXPretrain (`min_patches`,
   `min/max_mask_ratio`, all `cpm_*`, `cpm_pred_*`, `zscore_filter_*`, all `val_*`
   overrides, `lr`, `weight_decay`, `beta1/2`, `num_training_steps`, `num_warmup_steps`,
   `log_on_step`) **but**: `max_dim` is forced to 1 (univariate) — keep the hparam for config
   compat, assert it's 1; `loss_func: QuantileMTPLoss` default; keep the
   `loss_func.shift != module.predict_next` coercion warning block verbatim
   (`pretrain.py:129-138`); also coerce `loss_func.predict_mean` and
   `loss_func.quantile_levels` from the module.
4. **`forward`/`training_step`/`validation_step`**: module now returns
   `(preds, target, loc, scale)`; call the loss as
   ```python
   preds, target, loc, scale = self.module(**{f: batch[f] for f in
       list(self.seq_fields) + ["sample_id"]})
   loss = self.hparams.loss_func(
     pred=preds, target=target, loc=loc, scale=scale,
     prediction_mask=batch["prediction_mask"],
     observed_mask=batch["observed_mask"], sample_id=batch["sample_id"])
   ```
   `batch_size` logging: `batch["sample_id"].max(dim=1).values.sum()` still works (1/0).
   Replace `_extract_next_step_forecast` + val-metric loop with a direct `NMAEMetric` call
   (it takes the same kwargs as the loss).
5. **`configure_optimizers`**: keep the decay/no-decay split logic but with TimesFM types:
   ```python
   whitelist_params = (nn.Linear,)
   blacklist_params = (normalization.RMSNorm, nn.Embedding)
   ```
   and add explicit name-based no-decay for parameters that end in neither weight nor bias:
   `per_dim_scale` (from `PerDimScale`) — extend the loop:
   ```python
   elif pn.endswith("per_dim_scale") or pn.endswith("phase_shifts"):
     no_decay.add(fpn)
   ```
   Keep AdamW betas/eps and `get_scheduler(SchedulerType.COSINE_WITH_RESTARTS, ...)`
   exactly as in uni2ts.
6. **`_build_transform`**: copy verbatim (`pretrain.py:400-517`) with three edits:
   - `GetPatchSize(..., patch_sizes=self.module.patch_size, ...)` already matches (moiraix
     passes an int too — it means "fixed patch size").
   - `AddVariateIndex(..., max_dim=self.hparams.max_dim, randomize=False, ...)` (univariate;
     random ids are pointless and would index a nonexistent variate embedding — TimesFM has
     none, the field is just carried).
   - Everything else (SampleDimension → GetPatchSize → PatchCrop → PackFields →
     ZScoreSampleFilter → AddObservedMask → Impute → Patchify → AddVariateIndex →
     AddTimeIndex → MaskedPrediction → ContiguousPatchPrediction →
     ContiguousPatchMasking → ExtendMask → FlatPack* → SelectFields) **unchanged** — with
     `max_dim=1` the flat-pack steps produce exactly `(num_patches, patch)` arrays, and
     `PadCollate` right-pads to `max_seq_len`.
   `train_transform_map` / `val_transform_map` properties: copy verbatim.

### 3.2 CLI (`cli/train.py`, `cli/conf/pretrain/`)

- `cli/train.py`: **copy `uni2ts/cli/train.py` unchanged** except the hydra decorator
  (`@hydra.main(version_base="1.3", config_path="conf/pretrain", config_name="default")` —
  match whatever the uni2ts file uses, it resolves relative to the file) and add
  `import timesfm.pretrain  # noqa` so Hydra can instantiate `timesfm.pretrain.TimesFMXPretrain`.
  The whole DataModule/trainer/instantiate logic works as-is because our Lightning module
  fulfills the same contract (`seq_fields`, `pad_func_map`, `train_transform_map`,
  `val_transform_map`).
- `cli/conf/pretrain/default.yaml`: copy from uni2ts and change **only** the collate:
  ```yaml
  collate_fn:
    _target_: uni2ts.data.loader.PadCollate
    max_length: ${model.module_kwargs.max_seq_len}
    seq_fields: ${cls_getattr:${model._target_},seq_fields}
    pad_func_map: ${cls_getattr:${model._target_},pad_func_map}
  ```
  (both train_dataloader and val_dataloader), and the WandB project name (e.g. `timesfmx`).
  Keep the `uni2ts.callbacks.HuggingFaceCheckpoint` callbacks — they call
  `save_pretrained` on `pl_module.module`, which `TimesFMXModule` supports via the hub
  mixin. **Verify this on the first smoke run**; if the callback assumes a uni2ts class,
  vendor a 20-line copy into `src/timesfm/pretrain/callbacks.py`.
- `cli/conf/pretrain/data/`, `cli/conf/pretrain/val_data/`: **symlink** the uni2ts config
  dirs (`ln -s /srv/disk00/ctadler/uni2ts/cli/conf/pretrain/data cli/conf/pretrain/data`)
  — the yamls reference `uni2ts.data.builder.*` targets and env-var data paths only, nothing
  repo-relative, so they work unchanged. This gives you `gift_eval_pretrain_weighted`,
  `gift_eval_pretrain_moirai2{,_p10,_p45}` and `val_data=gift_eval_test` for free, including
  the synthetic-share weight math documented in the p10 file header.
- `cli/conf/pretrain/model/timesfmx_small.yaml` — experiment-scale config (~11M params,
  comparable to moirai-2.0-R-small):
  ```yaml
  _target_: timesfm.pretrain.TimesFMXPretrain
  module_kwargs:
    _target_: builtins.dict
    patch_size: 32
    num_predict_token: 4          # output_patch_len 128
    max_seq_len: 128              # 128 patches = 4096 steps context+horizon
    d_model: 384
    d_ff: 1024
    num_layers: 6
    num_heads: 8
    quantile_levels: ${as_tuple:[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
    predict_mean: true
    causal: true
    mask_inputs: false
    predict_next: true
    norm_mode: revin_causal
    train_scale_full_observed: false
    scale_prefix_ratio: null
    min_scale: 1.0e-5
  min_patches: 2
  max_dim: 1
  min_mask_ratio: 0.15
  max_mask_ratio: 0.5
  cpm_pred_c_mask_max: 1
  cpm_pred_p_mask_max: 0.0
  cpm_c_mask_max: 4
  cpm_p_mask_max: 0.0
  loss_func:
    _target_: timesfm.pretrain.loss.QuantileMTPLoss
    shift: true
    loss_positions: all           # TimesFM-style: every position trains
  val_metric: null                # NMAEMetric wired internally; or configure here
  val_min_mask_ratio: 0.3
  val_max_mask_ratio: 0.3
  lr: 1.0e-3
  weight_decay: 1.0e-1
  beta1: 0.9
  beta2: 0.98
  num_training_steps: ${mul:${trainer.max_epochs},${train_dataloader.num_batches_per_epoch}}
  num_warmup_steps: 10_000
  log_on_step: true
  ```
  Also add `timesfmx_moirai2_parity.yaml`: same but `norm_mode: context_std`,
  `scale_prefix_ratio: 0.3`, `loss_positions: prediction`, `min/max_mask_ratio: 0`,
  `cpm_pred_c_mask_max: 1`, `cpm_pred_p_fixed: 0.5`, `zscore_filter_prefix_ratio: 0.3`,
  `zscore_filter_threshold: 6.0`, `zscore_filter_max_frac_exceed: 0.01`, plus the `val_*`
  block copied from `uni2ts/cli/conf/pretrain/model/moiraix_moirai2_repro.yaml:61-67`.
  And `timesfmx_200m.yaml` with the full 1280/1280/20/16 dims, `max_seq_len: 512`.
- `${as_tuple:...}`, `${mul:...}`, `${cls_getattr:...}` resolvers come from
  `uni2ts.common.hydra_util`, imported by cli/train.py — keep that import.

### 3.3 SLURM (`slurm/scripts/train_timesfmx.sh`)

Model on `uni2ts/slurm/scripts/train_moirai2_repro.sh` (same partition/node/gres header):

```bash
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
```

Batch-size note from the Moirai2 repro postmortem (memory `moirai2-reproduction-gap`):
4 GPUs × 256 = effective 1024 vs paper 256 hurt the repro; scale `model.lr` or per-GPU batch
accordingly when comparing against paper recipes.

### Acceptance (PR 3)
- `python -m cli.train -cp conf/pretrain run_name=smoke model=timesfmx_small \
  data=gift_eval_pretrain_moirai2 val_data=gift_eval_test trainer.max_epochs=1 \
  train_dataloader.num_batches_per_epoch=20 trainer.devices=[7]` runs end-to-end on cuda:7,
  loss decreases, HF checkpoint appears under
  `outputs/pretrain/timesfmx_small/.../HF_checkpoints/last` and round-trips through
  `TimesFMXModule.from_pretrained`.
- One batch inspected by hand: `target.shape == (B, 128, 32)`, pad rows have
  `sample_id==0` suffix, prediction_mask marks a trailing block per row.

---

## PR 4 — Inference: AR methods, single_pass_horizon, trajectory sampling

**Files:** `src/timesfm/pretrain/distributions.py` (verbatim port of
`uni2ts/src/uni2ts/module/distributions.py` — it is pure torch, only reformat to 2-space),
`src/timesfm/pretrain/forecast.py`.

### 4.1 `TimesFMXForecast`

Implements the same GluonTS-predictor contract as `MoiraiXForecast` so PR 5's eval plugs in
with an import change. Univariate-only (`target_dim=1`), which removes ~80% of MoiraiX's
`_convert` complexity.

```python
"""Forecaster for TimesFMXModule with MoiraiX test-time levers."""

import math
from typing import Any, Optional

import lightning as L
import numpy as np
import torch
from einops import rearrange, repeat

from .distributions import QuantileKnotDistribution
from .module import TimesFMXModule


class TimesFMXForecast(L.LightningModule):
  """Levers:
    ar_method: None | "naive" | "branch" | "trajectory"
      (current-token models support None/"naive"/"branch" via full resweep).
    single_pass_horizon: steps committed by the first pass before AR; -1 = single
      pass only; None = num_predict_token patches (predict_next) else -1.
    freeze_stats_in_ar: don't fold AR commits into the running stats
      (revin_causal only; context_std stats are frozen by construction).
    ar_num_patches: patches committed per resweep step (current-token path).
    ar_num_trajectories / ar_u_scheme: trajectory MC config.
    Post-hoc flags (applied in predict()): infer_is_positive,
      fix_quantile_crossing, force_flip_invariance.
  """

  def __init__(self, prediction_length, context_length,
               module: Optional[TimesFMXModule] = None,
               module_kwargs: Optional[dict[str, Any]] = None,
               ar_method: Optional[str] = "naive",
               single_pass_horizon: Optional[int] = None,
               freeze_stats_in_ar: bool = False,
               ar_num_patches: int = 1,
               ar_num_trajectories: int = 128,
               ar_u_scheme: str = "iid",
               infer_is_positive: bool = True,
               fix_quantile_crossing: bool = True,
               force_flip_invariance: bool = False,
               target_dim: int = 1,
               feat_dynamic_real_dim: int = 0,
               past_feat_dynamic_real_dim: int = 0):
    super().__init__()
    assert target_dim == 1, "TimesFMX is univariate"
    assert ar_method in (None, "naive", "branch", "trajectory")
    self.save_hyperparameters(ignore=["module"])
    self.module = TimesFMXModule(**module_kwargs) if module is None else module
    self.module.eval()
    if ar_method == "trajectory" and not self.module.predict_next:
      raise ValueError("trajectory AR needs predict_next=True")

  # ---- batch-tensor plumbing (patched, LEFT-padded like stock TimesFM) ----
  def _patch(self, past_target, past_observed_target, past_is_pad):
    """(B,T,1) -> target (B,S,p), observed (B,S,p), time_id, prediction_mask.

    Left-pads T to a multiple of p; appends prediction patches (zeros,
    observed=True, prediction_mask=True) like MoiraiXForecast._convert.
    """
    p = self.module.patch_size
    B, T, _ = past_target.shape
    pad = (-T) % p
    def lpad(x, value=0.0):
      return torch.nn.functional.pad(x, (0, 0, pad, 0), value=value)
    tgt = rearrange(lpad(past_target), "b (s p) d -> b (d s) p", p=p)
    obs = rearrange(lpad(past_observed_target.float()), "b (s p) d -> b (d s) p",
                    p=p).bool()
    is_pad = torch.nn.functional.pad(past_is_pad.float(), (pad, 0), value=1.0)
    obs = obs & ~rearrange(is_pad, "b (s p) -> b s p", p=p).bool()
    Sc = tgt.shape[1]
    Sf = math.ceil(self.hparams.prediction_length / p)
    tgt = torch.cat([tgt, tgt.new_zeros(B, Sf, p)], dim=1)
    obs = torch.cat([obs, obs.new_ones(B, Sf, p, dtype=torch.bool)], dim=1)
    pm = torch.cat([tgt.new_zeros(B, Sc, dtype=torch.bool),
                    tgt.new_ones(B, Sf, dtype=torch.bool)], dim=1)
    # pad-invariant positions: first fully-padded patches get time_id 0 and are
    # excluded from attention via sample_id=0.
    patch_valid = obs.any(-1) | pm                      # (B, S)
    sample_id = patch_valid.long()
    time_id = (patch_valid.cumsum(-1) - 1).clamp(min=0)
    variate_id = torch.zeros_like(sample_id)
    return tgt, obs, sample_id, time_id, variate_id, pm, Sc, Sf

  # ---- core: iterative decode built on the training forward -------------
  def _run(self, tgt, obs, sid, tid, vid, pm, stats_pm=None):
    # stats_pm: mask passed to the module's STATS computation only (see
    # freeze_stats_in_ar). Requires the small module change described in the
    # implementation notes: `TimesFMXModule.forward(..., stats_prediction_mask=None)`
    # which _stats_mask uses in place of prediction_mask when provided.
    preds, _, loc, scale = self.module(
      tgt, obs, sid, tid, vid, pm,
      stats_prediction_mask=stats_pm if stats_pm is not None else pm)
    B, S, p = tgt.shape
    H = self.module.num_heads_out
    o = self.module.o
    return preds.reshape(B, S, o, H), loc, scale

  def forward(self, past_target, past_observed_target, past_is_pad, **_):
    tgt, obs, sid, tid, vid, pm, Sc, Sf = self._patch(
      past_target, past_observed_target, past_is_pad)
    p, npt = self.module.patch_size, self.module.num_predict_token
    Q = self.module.num_quantiles
    q0 = int(self.module.predict_mean)
    med = q0 + min(range(Q), key=lambda i:
                   abs(self.module.quantile_levels[i] - 0.5))
    horizon = self.hparams.prediction_length

    sph = self.hparams.single_pass_horizon
    first_commit = (npt if sph is None else
                    Sf if sph == -1 else max(1, math.ceil(sph / p)))
    first_commit = min(first_commit, Sf)
    if self.module.predict_next:
      first_commit = min(first_commit, npt)

    out_q = tgt.new_zeros(tgt.shape[0], Sf, p, Q)         # quantile forecasts

    def read_block(preds_osh, src_idx, n_patches):
      """Read n_patches forecast patches emitted at source position src_idx.
      preds_osh: (B[,N], S, o, H). Returns (B[,N], n_patches, p, H)."""
      blk = preds_osh[..., src_idx, : n_patches * p, :]
      return rearrange(blk, "... (k p) h -> ... k p h", p=p)

    committed = 0
    branch_dim = None
    frozen_stats_pm = pm.clone() if self.hparams.freeze_stats_in_ar else None
    while committed < Sf:
      preds, loc, scale = self._run(tgt, obs, sid, tid, vid, pm,
                                    stats_pm=frozen_stats_pm)
      if self.module.predict_next:
        src = Sc + committed - 1                          # last real/committed patch
      else:
        src = Sc + committed                              # the masked slot itself
      step = first_commit if committed == 0 else (
        min(npt, Sf - committed) if self.module.predict_next
        else min(self.hparams.ar_num_patches, Sf - committed))
      step = min(step, Sf - committed)
      blk = read_block(preds, src, step)                  # (..., step, p, H)
      blk = blk * scale[..., src, None, :, None] + loc[..., src, None, :, None]

      sl = slice(committed, committed + step)
      if branch_dim is None:
        out_q[:, sl] = blk[..., q0:]
        feed = blk[..., med]                              # (B, step, p)
      else:
        merged = rearrange(blk[..., q0:], "b n k p h -> b k p (n h)")
        qs = torch.quantile(merged, torch.tensor(
          self.module.quantile_levels, device=blk.device, dtype=torch.float32),
          dim=-1)
        out_q[:, sl] = rearrange(qs, "q b k p -> b k p q")
        feed = None                                       # per-branch feed below

      committed += step
      if committed >= Sf:
        break

      # ---- expansion on first AR step for branch / trajectory ----
      if committed == first_commit and self.hparams.ar_method in (
          "branch", "trajectory") and branch_dim is None:
        N = (Q if self.hparams.ar_method == "branch"
             else self.hparams.ar_num_trajectories)
        tgt, obs, sid, tid, vid, pm = [
          repeat(t, "b ... -> (b n) ...", n=N).clone()
          for t in (tgt, obs, sid, tid, vid, pm)]
        out_q_feed = blk                                   # (B, step, p, H)
        if self.hparams.ar_method == "branch":
          feed = rearrange(out_q_feed[..., q0:], "b k p q -> (b q) k p")
        else:
          feed = self._sample(out_q_feed[..., q0:], N)     # (B*N, step, p)
        branch_dim = N
      elif branch_dim is not None:
        last = rearrange(blk, "(b n) ... -> b n ...", n=branch_dim) \
          if blk.shape[0] != tgt.shape[0] else blk
        if self.hparams.ar_method == "branch":
          # each branch continues from the freshly merged quantile q of its index
          per_branch = rearrange(out_q[:, sl], "b k p q -> (b q) k p")
          feed = per_branch
        else:
          feed = self._sample(
            rearrange(blk[..., q0:], "(b n) k p q -> b n k p q", n=branch_dim),
            None)

      commit_slice = slice(Sc + committed - step, Sc + committed)
      tgt[:, commit_slice] = feed
      pm[:, commit_slice] = False                       # attention/tokenizer see commits
      obs[:, commit_slice] = True
      # frozen_stats_pm stays True over the whole horizon, so with
      # freeze_stats_in_ar the running/context stats never absorb AR commits.

    if branch_dim is not None and self.hparams.ar_method == "trajectory":
      # empirical quantiles across trajectories for ALL committed patches
      traj = rearrange(tgt[:, Sc:Sc + Sf], "(b n) k p -> b n k p", n=branch_dim)
      qs = torch.quantile(traj, torch.tensor(
        self.module.quantile_levels, device=traj.device, dtype=torch.float32),
        dim=1)
      out_q = rearrange(qs, "q b k p -> b k p q")

    fc = rearrange(out_q, "b k p q -> b q (k p)")[..., :horizon]
    return self._posthoc(fc, past_target)

  # ---- trajectory sampling (port of MoiraiXForecast._draw_u/_sample...) ----
  def _sample(self, qblk, n):
    """qblk: (B, k, p, Q) or (B, n, k, p, Q); returns (B*n, k, p) samples."""
    if qblk.dim() == 4:
      qblk = repeat(qblk, "b k p q -> b n k p q", n=n)
    dist = QuantileKnotDistribution(tails="gaussian")
    dist.fit(self.module.quantile_levels, qblk.detach())
    u = self._draw_u(qblk.shape[:-1], qblk.device, qblk.dtype,
                     self.hparams.ar_u_scheme)
    return rearrange(dist.ppf(u), "b n k p -> (b n) k p")

  def _draw_u(self, shape, device, dtype, scheme):
    # port verbatim from uni2ts/src/uni2ts/model/moiraix/forecast.py:1059-1079
    ...

  def _posthoc(self, fc, past_target):
    """fix_quantile_crossing (cummax/cummin from the median outward),
    infer_is_positive (clamp min 0 when the context was nonnegative),
    force_flip_invariance (second forward pass on -x, flip quantile axis,
    average) — port the three blocks from timesfm_2p5_torch.py:453-507,
    adapting indices: quantile axis here is dim 1 with NO mean column."""
    ...
```

**Implementation notes (read carefully, these are the fiddly bits):**

- The skeleton above runs a *full re-forward each AR step* (resweep) — correct for both
  causal and bidirectional models and for both norm modes, just not fast. This is the
  reference implementation; land it first, verify numbers, then (optional follow-up inside
  this PR) add the KV-cache fast path for `causal=True` models by threading
  `decode_cache` through `TimesFMXModule` the way stock `decode()` does
  (`timesfm_2p5_torch.py:115-219`). MoiraiX has the exact cache-vs-resweep equivalence
  test pattern to copy (`use_cache` flag + assert allclose).
- `freeze_stats_in_ar` (PR 1 follow-up edit): add an optional
  `stats_prediction_mask=None` kwarg to `TimesFMXModule.forward`; `_stats_mask` uses it in
  place of `prediction_mask` when provided. The forecaster keeps a frozen copy of the
  original prediction mask (`frozen_stats_pm` above) so AR commits stay out of the
  normalization statistics while attention/tokenizer see the updated masks. Note: when the
  flag is off, `_run` passes `pm` itself, so committed patches (pm=False) enter the running
  stats — reproducing stock TimesFM decode semantics.
- `branch` merge semantics must match MoiraiX (`forecast.py:695-713`): merge
  `(prev_branches × Q)` values with `torch.quantile` back down to Q, write those as the
  committed forecast, and continue each branch from its own quantile of the merged set.
- Median feedback for `naive` uses the *median quantile head*, not the mean head (index 0) —
  matches both MoiraiX and stock TimesFM (`decode_index=5` in the 10-head layout ≡ q0.5).
- `predict_next=False` (`mask_inputs=True` encoder-style) models: the read position is the
  masked slot itself (`src = Sc + committed`) and their single pass can cover the whole
  horizon (`single_pass_horizon=-1` default) — the loop above already encodes this via
  `first_commit=Sf`; make sure `read_block` then reads per-slot (positions `Sc..Sc+Sf-1`,
  first predicted patch each) instead of one source position — port the
  stride-slice trick from `MoiraiXForecast._forecast_current_token` (`forecast.py:789-811`).
- `create_predictor` / `describe_inputs` / `get_default_transform` / `hparams_context`:
  copy from `MoiraiXForecast` (`forecast.py:169-297, 1580-1625`) unchanged — they only
  depend on hparams and `self.module.quantile_levels`.
- Also port `predict()` (numpy convenience API, `forecast.py:924-1057`) trimmed to the
  univariate no-covariates case; it is what notebooks and quick scripts use.

### Acceptance (PR 4)
- Unit: monotone quantiles out of `fix_quantile_crossing`; flip-invariance flag makes
  `f(-x) == -flipud(f(x))` exactly; naive AR on an untrained model runs for
  `prediction_length` 1..3×`o` without shape errors for all 4 flag presets
  (decoder, encoder, encoder_ar, causal-encoder).
- Trajectory: with `ar_u_scheme="median"` and N=1, trajectory == naive (they both feed the
  median) — exact-equality test, same trick used for MoiraiX.
- `single_pass_horizon=32` (1 patch) vs default 128 produce different but finite forecasts.

---

## PR 5 — GIFT-Eval integration

**Files:** edits in `/srv/disk00/ctadler/gift-eval/moiraic_eval/evaluate_worker.py`,
new `slurm/scripts/eval_timesfmx.sh` (in this repo, pointing at gift-eval).

The worker (`evaluate_worker.py`) already dispatches on `--model-name` prefixes to build a
`*Forecast` + `create_predictor(batch_size)` per (dataset, term). Add:

```python
from timesfm.pretrain import TimesFMXForecast, TimesFMXModule
```

and a branch in its model-construction block (search for where `MoiraiXForecast(` is built;
mirror it):

```python
elif MODEL_NAME.startswith("timesfmx"):
  module = TimesFMXModule.from_pretrained(MODEL_PATH)
  model = TimesFMXForecast(
    module=module,
    prediction_length=pred_len,
    context_length=CONTEXT_LENGTH,
    target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
    ar_method=os.environ.get("TFMX_AR_METHOD", "naive"),
    single_pass_horizon=int(sph) if (sph := os.environ.get("TFMX_SPH")) else None,
  )
  predictor = model.create_predictor(batch_size=BATCH_SIZE)
```

Notes:
- GIFT-Eval has multivariate datasets; the worker evaluates Moirai models multivariately.
  For TimesFMX (univariate) follow the TimesFM convention: forecast each channel
  independently. Check how the worker handles `target_dim` for moirai2 (also effectively
  channel-independent) and reuse that path; if there is none, flatten channels into batch
  inside `TimesFMXForecast.forward` (past_target `(B,T,C)` → `(B*C,T,1)` → un-flatten).
  **This is the one real unknown in this PR — budget time for it.**
- Eval SLURM script: copy the uni2ts eval script pattern (8 workers, 1 GPU each,
  `--model-name timesfmx_<run> --model-path outputs/pretrain/.../HF_checkpoints/last
  --context-length 4000`), then `merge_results.py` as usual.
- Score anchors (55-dataset short split, geo-means — from memory
  `moirai2-reproduction-gap`): official moirai2 small = **0.938 MASE / 0.1096 CRPS**; best
  own MoiraiX = 0.989 / 0.1126; faithful moirai2 repro = ~1.15-1.20 / 0.130-0.132. A first
  TimesFMX-small run landing anywhere ≤1.3 MASE means the pipeline is sane; then iterate.

### Acceptance (PR 5)
- Single-dataset smoke: run the worker with `--max-prediction-length` on one small dataset
  (e.g. m4_hourly) on cuda:7 and confirm a CSV row with finite MASE/CRPS.
- Full 55-dataset run via SLURM completes; results merge into
  `gift-eval/results/<run>/all_results_short.csv`.

---

## PR 6 — Tests, parity locks, and the first real experiment matrix

1. **Weight parity lock** (`tests/test_timesfmx_parity.py`): default-flag TimesFMX at
   200M dims must load `google/timesfm-2.5-200m-pytorch` weights with
   `strict=False` reporting **zero missing keys for the backbone** (only
   `output_projection_quantiles.*` differs when the continuous head is off). This enables
   warm-start experiments.
2. **Warm-start equivalence** (slow test, `--run-slow`): load google weights into TimesFMX,
   run `TimesFMXForecast` naive AR with `norm_mode="revin_causal"`,
   `freeze_stats_in_ar=False`, `single_pass_horizon=None` on a fixed sine input, and compare
   against stock `TimesFM_2p5_200M_torch.forecast_naive` — should match to float tolerance.
   This is the strongest possible correctness check for PR 1 + PR 4; if it passes, the
   training code is building the same function the released model computes.
3. **Transform smoke** (`tests/test_timesfmx_transforms.py`): build
   `TimesFMXPretrain._build_transform(...)`, feed a synthetic
   `{"target": np.ndarray, "freq": "H", ...}` entry (copy fixture style from
   `uni2ts/test/`), assert output fields/shapes/dtypes and that CPM fills are finite with
   `observed_mask=False`.
4. **Experiment matrix** (what these levers were built for — record in the run log):
   - decoder baseline: `causal, !mask_inputs, predict_next, revin_causal, loss=all`
     (= TimesFM recipe on the Moirai2 data mixture) vs `moiraix_decoder` runs.
   - normalization ablation: `revin_causal` vs `context_std(+prefix 0.3)` on the same seed.
   - objective ablation: `loss_positions all` vs `prediction`.
   - masking: CPM on/off (`cpm_p_mask_max 0 → 0.5`), `cpm_pred_p_fixed 0.5`.
   - inference sweep on the best checkpoint: `ar_method × single_pass_horizon ×
     freeze_stats_in_ar` (pure eval-time, no retraining; drive via the worker env vars).

---

## Known gotchas / things that will bite

- **`observed_mask` polarity flips at the tokenizer**: uni2ts convention is True=observed;
  TimesFM tokenizer wants True=missing. The module flips it exactly once
  (`masks = ~observed_mask | pad`). Never flip anywhere else.
- **Mean head index 0**: every quantile-indexing site must offset by
  `int(predict_mean)` (loss, median feedback, branch merge, distribution fit, posthoc
  crossing fix). Grep for `q0` before shipping.
- **`torch.quantile` is float32-only** — cast branch/trajectory merges if training bf16
  weights leak into eval tensors (MoiraiX hit this; it always builds the levels tensor as
  float32).
- **`SampleDimension(max_dim=1)`** picks 1 random variate per multivariate series per draw —
  that is the intended univariate-ization for training (TimesFM paper does the same).
- **`PadCollate` requires every sample ≤ `max_length`** (assert inside) — `PatchCrop` is
  given `max_patches=self.module.max_seq_len`, keep those two config-linked
  (`${model.module_kwargs.max_seq_len}`).
- **Do not left-pad at train time.** RoPE uses `time_id` (starts at 0 for real tokens either
  way), attention/loss mask pads out; left/right only matters for code that assumes
  *leading* masked patches (`num_all_masked_kv`) — which the training path bypasses via the
  explicit `attn_mask`.
- **wandb project**: runs log to wandb + tensorboard via the copied default.yaml; set
  `project: timesfmx` so they don't mix with moirai runs.
- **The flax stack is untouched** by all of this; don't try to keep it in sync.
