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

"""Forecaster for TimesFMXModule with MoiraiX test-time levers."""

import math
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Generator, List, Optional

import lightning as L
import numpy as np
import torch
from einops import rearrange, repeat
from gluonts.model import Input, InputSpec
from gluonts.model.forecast_generator import QuantileForecastGenerator
from gluonts.torch import PyTorchPredictor
from gluonts.transform import (
  AddObservedValuesIndicator,
  AsNumpyArray,
  CausalMeanValueImputation,
  ExpandDimArray,
  TestSplitSampler,
  Transformation,
)
from gluonts.transform.split import TFTInstanceSplitter
from uni2ts.transform.imputation import CausalMeanImputation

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

  def __init__(
    self,
    prediction_length,
    context_length,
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
    past_feat_dynamic_real_dim: int = 0,
  ):
    super().__init__()
    assert target_dim == 1, "TimesFMX is univariate"
    assert ar_method in (None, "naive", "branch", "trajectory")
    self.save_hyperparameters(ignore=["module"])
    self.module = TimesFMXModule(**module_kwargs) if module is None else module
    self.module.eval()
    if ar_method == "trajectory" and not self.module.predict_next:
      raise ValueError("trajectory AR needs predict_next=True")

  # ------------------------------------------------------------------ #
  # GluonTS predictor plumbing -- ported unchanged from MoiraiXForecast #
  # (only depends on hparams and self.module.quantile_levels).         #
  # ------------------------------------------------------------------ #
  @contextmanager
  def hparams_context(
    self,
    prediction_length: Optional[int] = None,
    target_dim: Optional[int] = None,
    feat_dynamic_real_dim: Optional[int] = None,
    past_feat_dynamic_real_dim: Optional[int] = None,
    context_length: Optional[int] = None,
  ) -> Generator["TimesFMXForecast", None, None]:
    kwargs = {
      "prediction_length": prediction_length,
      "target_dim": target_dim,
      "feat_dynamic_real_dim": feat_dynamic_real_dim,
      "past_feat_dynamic_real_dim": past_feat_dynamic_real_dim,
      "context_length": context_length,
    }
    old_hparams = deepcopy(self.hparams)
    for kw, arg in kwargs.items():
      if arg is not None:
        self.hparams[kw] = arg

    yield self

    for kw in kwargs:
      self.hparams[kw] = old_hparams[kw]

  def create_predictor(
    self,
    batch_size: int,
    device: str = "auto",
  ) -> PyTorchPredictor:
    ts_fields = []
    if self.hparams.feat_dynamic_real_dim > 0:
      ts_fields.append("feat_dynamic_real")
      ts_fields.append("observed_feat_dynamic_real")
    past_ts_fields = []
    if self.hparams.past_feat_dynamic_real_dim > 0:
      past_ts_fields.append("past_feat_dynamic_real")
      past_ts_fields.append("past_observed_feat_dynamic_real")
    instance_splitter = TFTInstanceSplitter(
      instance_sampler=TestSplitSampler(),
      past_length=self.past_length,
      future_length=self.hparams.prediction_length,
      observed_value_field="observed_target",
      time_series_fields=ts_fields,
      past_time_series_fields=past_ts_fields,
    )
    return PyTorchPredictor(
      input_names=self.prediction_input_names,
      prediction_net=self,
      batch_size=batch_size,
      prediction_length=self.hparams.prediction_length,
      input_transform=self.get_default_transform() + instance_splitter,
      forecast_generator=QuantileForecastGenerator(self.module.quantile_levels),
      device=device,
    )

  def describe_inputs(self, batch_size: int = 1) -> InputSpec:
    data = {
      "past_target": Input(
        shape=(batch_size, self.past_length, self.hparams.target_dim),
        dtype=torch.float,
      ),
      "past_observed_target": Input(
        shape=(batch_size, self.past_length, self.hparams.target_dim),
        dtype=torch.bool,
      ),
      "past_is_pad": Input(
        shape=(batch_size, self.past_length),
        dtype=torch.bool,
      ),
    }
    if self.hparams.feat_dynamic_real_dim > 0:
      data["feat_dynamic_real"] = Input(
        shape=(
          batch_size,
          self.past_length + self.hparams.prediction_length,
          self.hparams.feat_dynamic_real_dim,
        ),
        dtype=torch.float,
      )
      data["observed_feat_dynamic_real"] = Input(
        shape=(
          batch_size,
          self.past_length + self.hparams.prediction_length,
          self.hparams.feat_dynamic_real_dim,
        ),
        dtype=torch.bool,
      )
    if self.hparams.past_feat_dynamic_real_dim > 0:
      data["past_feat_dynamic_real"] = Input(
        shape=(
          batch_size,
          self.past_length,
          self.hparams.past_feat_dynamic_real_dim,
        ),
        dtype=torch.float,
      )
      data["past_observed_feat_dynamic_real"] = Input(
        shape=(
          batch_size,
          self.past_length,
          self.hparams.past_feat_dynamic_real_dim,
        ),
        dtype=torch.bool,
      )
    return InputSpec(data=data, zeros_fn=torch.zeros)

  @property
  def prediction_input_names(self) -> list[str]:
    return list(self.describe_inputs())

  @property
  def training_input_names(self):
    return self.prediction_input_names + ["future_target", "future_observed_values"]

  @property
  def past_length(self) -> int:
    return self.hparams.context_length

  def get_default_transform(self) -> Transformation:
    transform = AsNumpyArray(
      field="target",
      expected_ndim=1 if self.hparams.target_dim == 1 else 2,
      dtype=np.float32,
    )
    if self.hparams.target_dim == 1:
      transform += AddObservedValuesIndicator(
        target_field="target",
        output_field="observed_target",
        imputation_method=CausalMeanValueImputation(),
        dtype=bool,
      )
      transform += ExpandDimArray(field="target", axis=0)
      transform += ExpandDimArray(field="observed_target", axis=0)
    else:
      transform += AddObservedValuesIndicator(
        target_field="target",
        output_field="observed_target",
        dtype=bool,
      )

    if self.hparams.feat_dynamic_real_dim > 0:
      transform += AsNumpyArray(
        field="feat_dynamic_real",
        expected_ndim=2,
        dtype=np.float32,
      )
      transform += AddObservedValuesIndicator(
        target_field="feat_dynamic_real",
        output_field="observed_feat_dynamic_real",
        dtype=bool,
      )

    if self.hparams.past_feat_dynamic_real_dim > 0:
      transform += AsNumpyArray(
        field="past_feat_dynamic_real",
        expected_ndim=2,
        dtype=np.float32,
      )
      transform += AddObservedValuesIndicator(
        target_field="past_feat_dynamic_real",
        output_field="past_observed_feat_dynamic_real",
        dtype=bool,
      )
    return transform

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
    obs = rearrange(
      lpad(past_observed_target.float()), "b (s p) d -> b (d s) p", p=p
    ).bool()
    is_pad = torch.nn.functional.pad(past_is_pad.float(), (pad, 0), value=1.0)
    obs = obs & ~rearrange(is_pad, "b (s p) -> b s p", p=p).bool()
    Sc = tgt.shape[1]
    Sf = math.ceil(self.hparams.prediction_length / p)
    tgt = torch.cat([tgt, tgt.new_zeros(B, Sf, p)], dim=1)
    obs = torch.cat([obs, obs.new_ones(B, Sf, p, dtype=torch.bool)], dim=1)
    pm = torch.cat(
      [
        tgt.new_zeros(B, Sc, dtype=torch.bool),
        tgt.new_ones(B, Sf, dtype=torch.bool),
      ],
      dim=1,
    )
    # pad-invariant positions: first fully-padded patches get time_id 0 and are
    # excluded from attention via sample_id=0.
    patch_valid = obs.any(-1) | pm  # (B, S)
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
      tgt,
      obs,
      sid,
      tid,
      vid,
      pm,
      stats_prediction_mask=stats_pm if stats_pm is not None else pm,
    )
    B, S, p = tgt.shape
    H = self.module.num_heads_out
    o = self.module.o
    return preds.reshape(B, S, o, H), loc, scale

  def _forecast(self, past_target, past_observed_target, past_is_pad):
    """The full-resweep AR loop -- returns raw quantile forecasts (B, Q, horizon)
    with NO post-hoc adjustment applied (used both for the primary pass and, in
    `force_flip_invariance`, for the second pass on the negated context)."""
    tgt, obs, sid, tid, vid, pm, Sc, Sf = self._patch(
      past_target, past_observed_target, past_is_pad
    )
    p, npt = self.module.patch_size, self.module.num_predict_token
    Q = self.module.num_quantiles
    q0 = int(self.module.predict_mean)
    med = q0 + min(range(Q), key=lambda i: abs(self.module.quantile_levels[i] - 0.5))
    horizon = self.hparams.prediction_length

    sph = self.hparams.single_pass_horizon
    first_commit = (
      npt if sph is None else Sf if sph == -1 else max(1, math.ceil(sph / p))
    )
    first_commit = min(first_commit, Sf)
    if self.module.predict_next:
      first_commit = min(first_commit, npt)

    out_q = tgt.new_zeros(tgt.shape[0], Sf, p, Q)  # quantile forecasts

    def read_block(preds_osh, src_idx, n_patches):
      """Read n_patches forecast patches emitted at source position src_idx.
      preds_osh: (B[,N], S, o, H). Returns (B[,N], n_patches, p, H)."""
      blk = preds_osh[..., src_idx, : n_patches * p, :]
      return rearrange(blk, "... (k p) h -> ... k p h", p=p)

    committed = 0
    branch_dim = None
    frozen_stats_pm = pm.clone() if self.hparams.freeze_stats_in_ar else None
    while committed < Sf:
      preds, loc, scale = self._run(
        tgt, obs, sid, tid, vid, pm, stats_pm=frozen_stats_pm
      )
      if self.module.predict_next:
        src = Sc + committed - 1  # last real/committed patch
      else:
        src = Sc + committed  # the masked slot itself
      step = (
        first_commit
        if committed == 0
        else (
          min(npt, Sf - committed)
          if self.module.predict_next
          else min(self.hparams.ar_num_patches, Sf - committed)
        )
      )
      step = min(step, Sf - committed)
      blk = read_block(preds, src, step)  # (..., step, p, H)
      blk = blk * scale[..., src, None, :, None] + loc[..., src, None, :, None]

      sl = slice(committed, committed + step)
      if branch_dim is None:
        out_q[:, sl] = blk[..., q0:]
      else:
        # blk is (B*N, step, p, H): split the branch/trajectory dim, then merge
        # the (branch x quantile) values back down to Q via empirical quantiles.
        merged = rearrange(blk[..., q0:], "(b n) k p q -> b k p (n q)", n=branch_dim)
        qs = torch.quantile(
          merged,
          torch.tensor(
            self.module.quantile_levels, device=blk.device, dtype=torch.float32
          ),
          dim=-1,
        )
        out_q[:, sl] = rearrange(qs, "q b k p -> b k p q")

      # ---- compute the feed for THIS block, expanding to branches /
      # trajectories on the first AR step. The block is always committed to
      # ``tgt`` below (including the final block) so the trajectory aggregation
      # over committed values is complete.
      if branch_dim is None and self.hparams.ar_method in ("branch", "trajectory"):
        N = (
          Q if self.hparams.ar_method == "branch" else self.hparams.ar_num_trajectories
        )
        tgt, obs, sid, tid, vid, pm = [
          repeat(t, "b ... -> (b n) ...", n=N).clone()
          for t in (tgt, obs, sid, tid, vid, pm)
        ]
        if frozen_stats_pm is not None:
          frozen_stats_pm = repeat(frozen_stats_pm, "b ... -> (b n) ...", n=N).clone()
        branch_dim = N
        if self.hparams.ar_method == "branch":
          feed = rearrange(blk[..., q0:], "b k p q -> (b q) k p")
        else:
          feed = self._sample(blk[..., q0:], N)  # (B*N, step, p)
      elif branch_dim is None:  # naive / None: median-head feedback
        feed = blk[..., med]  # (B, step, p)
      elif self.hparams.ar_method == "branch":
        # each branch continues from its own index of the freshly merged quantiles
        feed = rearrange(out_q[:, sl], "b k p q -> (b q) k p")
      else:  # trajectory continuation
        feed = self._sample(
          rearrange(blk[..., q0:], "(b n) k p q -> b n k p q", n=branch_dim),
          None,
        )

      commit_slice = slice(Sc + committed, Sc + committed + step)
      tgt[:, commit_slice] = feed
      pm[:, commit_slice] = False  # attention/tokenizer see commits
      obs[:, commit_slice] = True
      # frozen_stats_pm stays True over the whole horizon, so with
      # freeze_stats_in_ar the running/context stats never absorb AR commits.
      committed += step

    if branch_dim is not None and self.hparams.ar_method == "trajectory":
      # empirical quantiles across trajectories for ALL committed patches
      traj = rearrange(tgt[:, Sc : Sc + Sf], "(b n) k p -> b n k p", n=branch_dim)
      qs = torch.quantile(
        traj,
        torch.tensor(
          self.module.quantile_levels, device=traj.device, dtype=torch.float32
        ),
        dim=1,
      )
      out_q = rearrange(qs, "q b k p -> b k p q")

    fc = rearrange(out_q, "b k p q -> b q (k p)")[..., :horizon]
    return fc

  def forward(self, past_target, past_observed_target, past_is_pad, **_):
    fc = self._forecast(past_target, past_observed_target, past_is_pad)
    return self._posthoc(fc, past_target, past_observed_target, past_is_pad)

  # ---- trajectory sampling (port of MoiraiXForecast._draw_u/_sample...) ----
  def _sample(self, qblk, n):
    """qblk: (B, k, p, Q) or (B, n, k, p, Q); returns (B*n, k, p) samples."""
    if qblk.dim() == 4:
      qblk = repeat(qblk, "b k p q -> b n k p q", n=n)
    dist = QuantileKnotDistribution(tails="gaussian")
    dist.fit(self.module.quantile_levels, qblk.detach())
    u = self._draw_u(qblk.shape[:-1], qblk.device, qblk.dtype, self.hparams.ar_u_scheme)
    return rearrange(dist.ppf(u), "b n k p -> (b n) k p")

  def _draw_u(self, shape, device, dtype, scheme, generator=None):
    # ported verbatim from uni2ts/src/uni2ts/model/moiraix/forecast.py:1059-1079
    B, M, T, P = shape
    if scheme == "iid":
      return torch.rand(shape, device=device, dtype=dtype, generator=generator)
    if scheme == "stratified":
      base = torch.arange(M, device=device, dtype=dtype).view(1, M, 1, 1)
      jitter = torch.rand(shape, device=device, dtype=dtype, generator=generator)
      return (base + jitter) / M
    if scheme == "antithetic":
      assert M % 2 == 0
      half = torch.rand(
        (B, M // 2, T, P), device=device, dtype=dtype, generator=generator
      )
      return torch.cat([half, 1.0 - half], dim=1)
    if scheme == "quantile":
      q = torch.tensor(self.module.quantile_levels, device=device, dtype=dtype)
      assert M == q.numel()
      return q.view(1, M, 1, 1).expand(shape).contiguous()
    if scheme == "median":
      return torch.full(shape, 0.5, device=device, dtype=dtype)
    raise ValueError(scheme)

  def _fix_quantile_crossing(self, fc):
    """Enforce monotone-nondecreasing quantiles along dim=1 (no mean column
    here -- unlike stock TimesFM's (o,H) layout, `fc` is (B, Q, horizon) with
    dim=1 running over `module.quantile_levels` directly). Sweeps outward
    from the median quantile with cummin below it / cummax above it -- the
    dense analog of `timesfm_2p5_torch.py`'s explicit index loop, generalized
    to an arbitrary quantile grid and median position."""
    Q = fc.shape[1]
    med = min(range(Q), key=lambda i: abs(self.module.quantile_levels[i] - 0.5))
    for i in range(med - 1, -1, -1):
      fc[:, i] = torch.minimum(fc[:, i], fc[:, i + 1])
    for i in range(med + 1, Q):
      fc[:, i] = torch.maximum(fc[:, i], fc[:, i - 1])
    return fc

  def _posthoc(self, fc, past_target, past_observed_target, past_is_pad):
    """fix_quantile_crossing (cummax/cummin from the median outward),
    infer_is_positive (clamp min 0 when the context was nonnegative),
    force_flip_invariance (second forward pass on -x, flip quantile axis,
    average) -- ported from timesfm_2p5_torch.py:453-507, adapted: the
    quantile axis here (dim=1) has NO mean column, so the "flip" is a plain
    `torch.flip` over the whole axis (stock code keeps index 0 fixed and
    flips 1:) and no `q0` offset is needed when indexing `fc` (it is only
    needed against the module's own (mean, quantiles) head layout, which
    this function never touches directly)."""
    if self.hparams.force_flip_invariance:
      flipped = self._forecast(-past_target, past_observed_target, past_is_pad)
      flipped = torch.flip(flipped, dims=(1,))
      fc = (fc - flipped) / 2

    if self.hparams.fix_quantile_crossing:
      fc = self._fix_quantile_crossing(fc)

    if self.hparams.infer_is_positive:
      is_positive = (past_target >= 0).all(dim=1).unsqueeze(-1)  # (B, 1, 1)
      fc = torch.where(is_positive, fc.clamp(min=0), fc)

    return fc

  def predict(
    self,
    past_target: List[np.ndarray],
  ) -> np.ndarray:
    """Numpy convenience API, trimmed to the univariate no-covariates case
    (ported from MoiraiXForecast.predict, forecast.py:924-1057)."""
    data_entry = {"past_target": past_target}
    data_entry["past_observed_target"] = [~np.isnan(x) for x in past_target]

    impute = CausalMeanImputation()

    def process_sample(sample):
      arr = np.asarray(sample)
      if arr.ndim == 1:
        arr = arr[:, np.newaxis]
      if np.issubdtype(arr.dtype, np.number) and np.isnan(arr).any():
        arr = impute(arr)
      return arr

    for key in ("past_target", "past_observed_target"):
      data_entry[key] = [process_sample(sample) for sample in data_entry[key]]

    batch_size = len(data_entry["past_target"])
    context_length = self.hparams.context_length
    data_entry["past_is_pad"] = np.zeros((batch_size, context_length), dtype=bool)

    for idx in range(batch_size):
      tgt = data_entry["past_target"][idx]
      obs = data_entry["past_observed_target"][idx]
      if tgt.shape[0] > context_length:
        data_entry["past_target"][idx] = tgt[-context_length:, :]
        data_entry["past_observed_target"][idx] = obs[-context_length:, :]
      elif tgt.shape[0] < context_length:
        pad_length = context_length - tgt.shape[0]
        pad_block = np.full((pad_length, tgt.shape[-1]), tgt[0], dtype=tgt.dtype)
        data_entry["past_target"][idx] = np.concatenate([pad_block, tgt], axis=0)
        obs_pad = np.zeros((pad_length, obs.shape[-1]), dtype=bool)
        data_entry["past_observed_target"][idx] = np.concatenate([obs_pad, obs], axis=0)
        data_entry["past_is_pad"][idx, :pad_length] = True

    past_target_t = torch.tensor(
      np.array(data_entry["past_target"]), device=self.device, dtype=torch.float32
    )
    past_observed_target_t = torch.tensor(
      np.array(data_entry["past_observed_target"]),
      device=self.device,
      dtype=torch.bool,
    )
    past_is_pad_t = torch.tensor(
      data_entry["past_is_pad"], device=self.device, dtype=torch.bool
    )

    with torch.no_grad():
      predictions = (
        self(past_target_t, past_observed_target_t, past_is_pad_t)
        .detach()
        .cpu()
        .numpy()
      )
    return predictions
