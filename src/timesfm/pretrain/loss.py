# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense multi-token quantile loss + val metric for TimesFMX.

Dense-tensor analog of uni2ts ``PackedQuantileMTPLoss``
(src/uni2ts/loss/packed/quantile.py). Differences from the packed version:
  (a) TimesFM ``(o, H)`` head layout with an optional mean head at index 0;
  (b) one univariate series per row (no packed multi-series boundaries); the
      only within-row boundary is the trailing pad (sample_id == 0), which is
      handled exactly like the packed ``same_id`` guard -- per-offset, so
      *partial* windows that reach into the pad still contribute their valid
      offsets (matches the packed reference, and the ported boundary tests);
  (c) per-position loc/scale, so targets are normalized in the SOURCE
      position's space (required for revin_causal to match the prediction
      space);
  (d) the ``loss_positions`` lever ("prediction" | "all").

Note on ``loss_positions="prediction"``: a target patch contributes iff *it*
lies in the prediction window (target-window semantics, identical to the packed
MoiraiX loss), NOT iff its source position is masked. This keeps boundary
forecasts (the last context position predicting the first prediction patch)
in the loss, which is what MoiraiX trains on.
"""

from typing import Optional

import torch
from torch import nn


class QuantileMTPLoss(nn.Module):
  """Pinball loss over npt future patches per position, TimesFM head layout.

  pred:   (B, S, o*H) with o = npt*p; H = int(predict_mean) + Q; head axis
          fastest (matches reshape(B, S, o, H) like TimesFM decode()).
  target: (B, S, p) RAW (unnormalized) values.
  loc/scale: (B, S, 1) per-position stats from the module; targets are
          normalized with the SOURCE position's stats.
  shift:  True -> position t predicts patches t+1..t+npt (next-token);
          False -> t..t+npt-1 (current-token). Must equal module.predict_next.
  loss_positions: "prediction" -> only target patches inside the prediction
          window contribute (Moirai2-style); "all" -> every valid target patch
          contributes (TimesFM/GPT-style).
  mean_head: "mae" | "mse" | None - loss on head index 0 when predict_mean.
  loss_clamp: cap each position's loss at this value before the masked mean
          (None disables). Bounds the reported loss and neutralizes the
          flat-patch spikes that per-patch revin + small min_scale produce
          (a near-constant patch -> tiny scale -> huge normalized target ->
          O(1e3-1e5) pinball at that one position). Clamping per-position
          (not the batch scalar) keeps full gradient on the normal positions
          while zeroing only the saturated outliers.
  """

  def __init__(
    self,
    quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    predict_mean=True,
    shift=True,
    loss_positions="prediction",
    mean_head="mae",
    mean_head_weight=1.0,
    loss_clamp: Optional[float] = 50.0,
  ):
    super().__init__()
    assert loss_positions in ("prediction", "all")
    assert mean_head in ("mae", "mse", None)
    assert loss_clamp is None or loss_clamp > 0
    self.quantile_levels = tuple(quantile_levels)
    self.predict_mean = predict_mean
    self.shift = shift
    self.loss_positions = loss_positions
    self.mean_head = mean_head
    self.mean_head_weight = mean_head_weight
    self.loss_clamp = loss_clamp

  def forward(
    self, pred, target, loc, scale, prediction_mask, observed_mask, sample_id, **_
  ):
    B, S, p = target.shape
    Q = len(self.quantile_levels)
    H = Q + int(self.predict_mean)
    o = pred.shape[-1] // H
    npt = o // p

    pred = pred.reshape(B, S, o, H)  # (B,S,o,H)

    # Rolling windows of npt consecutive patches, flattened to o steps
    # (npt outer, p inner) -- chronological.
    def to_o(x):  # x: (B, S, p) bool/float -> windowed (B, S', o)
      w = x.unfold(-2, npt, 1)  # (B,S',p,npt)
      return w.permute(0, 1, 3, 2).reshape(B, -1, o)

    win = to_o(target)  # (B,S',o)
    obs_win = to_o(observed_mask)  # (B,S',o) bool
    valid = sample_id > 0  # (B,S)
    # per-offset target validity / prediction membership at patch granularity,
    # expanded to o (each patch value repeated p times).
    valid_win = valid.unfold(-1, npt, 1).repeat_interleave(p, dim=-1)  # (B,S',o)
    pm_win = prediction_mask.unfold(-1, npt, 1).repeat_interleave(p, dim=-1)

    if self.shift:
      pred = pred[:, :-npt]  # sources 0..S-npt-1
      loc_src, scale_src = loc[:, :-npt], scale[:, :-npt]
      src_valid = valid[:, :-npt]
      win, obs_win, valid_win, pm_win = (
        win[:, 1:],
        obs_win[:, 1:],
        valid_win[:, 1:],
        pm_win[:, 1:],
      )
    else:
      Sp = win.shape[1]
      pred = pred[:, :Sp]
      loc_src, scale_src = loc[:, :Sp], scale[:, :Sp]
      src_valid = valid[:, :Sp]

    win = (win - loc_src) / scale_src  # source-position space

    mask = obs_win & valid_win & src_valid.unsqueeze(-1)
    if self.loss_positions == "prediction":
      mask = mask & pm_win
    mask = mask.to(pred.dtype)  # (B,S',o)

    q0 = int(self.predict_mean)
    qpred = pred[..., q0:]  # (B,S',o,Q)
    ql = torch.tensor(self.quantile_levels, device=pred.device, dtype=pred.dtype).view(
      1, 1, 1, Q
    )
    err = win.unsqueeze(-1) - qpred
    pinball = torch.maximum(ql * err, (ql - 1.0) * err)  # (B,S',o,Q)
    loss = pinball.mean(dim=-1)  # avg over quantiles -> (B,S',o)
    if self.predict_mean and self.mean_head is not None:
      merr = win - pred[..., 0]
      mloss = merr.abs() if self.mean_head == "mae" else merr.pow(2)
      loss = loss + self.mean_head_weight * mloss

    if self.loss_clamp is not None:
      loss = loss.clamp(max=self.loss_clamp)

    # NaN-safe masked mean: zero the loss at masked-out positions BEFORE the
    # multiply. `loss * mask` would compute nan * 0 == nan for any non-finite
    # position (which loss_clamp does NOT strip), poisoning the batch scalar
    # and, via backward, permanently corrupting the weights.
    mask_bool = mask > 0
    loss = torch.where(mask_bool, loss, torch.zeros_like(loss))
    total = loss.sum()
    denom = mask.sum().clamp(min=1.0)
    return total / denom


class NMAEMetric(nn.Module):
  """Median-head one-step NMAE on the prediction window (val metric).

  Mirrors MoiraiXPretrain._extract_next_step_forecast + PackedNMAELoss: slice
  the FIRST predicted patch's median head, align (+1 if shift), and compute
  sum|err| / sum|target| over prediction-mask positions (in normalized space).
  """

  def __init__(
    self,
    quantile_levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    predict_mean=True,
    shift=True,
  ):
    super().__init__()
    self.q = tuple(quantile_levels)
    self.predict_mean = predict_mean
    self.shift = shift

  def forward(
    self, pred, target, loc, scale, prediction_mask, observed_mask, sample_id, **_
  ):
    B, S, p = target.shape
    Q = len(self.q)
    H = Q + int(self.predict_mean)
    o = pred.shape[-1] // H
    med = int(self.predict_mean) + min(range(Q), key=lambda i: abs(self.q[i] - 0.5))
    pred = pred.reshape(B, S, o, H)[..., :p, med]  # first patch, median head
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
      (scaled_tgt.abs() * m).sum().clamp(min=1e-8)
    )
