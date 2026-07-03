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

"""Tests for TimesFMXForecast (PR 4): AR methods, posthoc, single_pass_horizon."""

import pytest
import torch

from timesfm.pretrain import TimesFMXForecast, TimesFMXModule

PRESETS = {
  "decoder": dict(causal=True, mask_inputs=False, predict_next=True),
  "encoder": dict(causal=False, mask_inputs=True, predict_next=False),
  "encoder_ar": dict(causal=False, mask_inputs=True, predict_next=True),
  "causal_encoder": dict(causal=True, mask_inputs=True, predict_next=False),
}


def _module(**flags):
  base = dict(
    patch_size=4,
    num_predict_token=2,
    max_seq_len=64,
    d_model=32,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    norm_mode="revin_causal",
  )
  base.update(flags)
  torch.manual_seed(0)
  return TimesFMXModule(**base)


def _ctx(B=2, T=40):
  torch.manual_seed(1)
  return (
    torch.randn(B, T, 1),
    torch.ones(B, T, 1, dtype=torch.bool),
    torch.zeros(B, T, dtype=torch.bool),
  )


@pytest.mark.parametrize("name,flags", PRESETS.items())
@pytest.mark.parametrize("horizon_mult", [1, 2, 3])
def test_naive_ar_shapes_all_presets(name, flags, horizon_mult):
  m = _module(**flags)
  o = m.o  # npt * patch = 8
  horizon = horizon_mult * o
  f = TimesFMXForecast(
    prediction_length=horizon, context_length=40, module=m, ar_method="naive"
  )
  pt, po, pp = _ctx()
  out = f(past_target=pt, past_observed_target=po, past_is_pad=pp)
  assert out.shape == (2, m.num_quantiles, horizon)
  assert torch.isfinite(out).all()


def test_fix_quantile_crossing_monotone():
  m = _module(**PRESETS["decoder"])
  f = TimesFMXForecast(
    prediction_length=8,
    context_length=40,
    module=m,
    ar_method="naive",
    fix_quantile_crossing=True,
    infer_is_positive=False,
  )
  pt, po, pp = _ctx()
  out = f(past_target=pt, past_observed_target=po, past_is_pad=pp)
  # quantile axis is dim 1; must be non-decreasing after the crossing fix.
  diffs = out[:, 1:, :] - out[:, :-1, :]
  assert (diffs >= -1e-5).all(), diffs.min()


def test_force_flip_invariance():
  m = _module(**PRESETS["decoder"])
  f = TimesFMXForecast(
    prediction_length=8,
    context_length=40,
    module=m,
    ar_method="naive",
    force_flip_invariance=True,
    infer_is_positive=False,
    fix_quantile_crossing=False,
  )
  pt, po, pp = _ctx()
  fx = f(past_target=pt, past_observed_target=po, past_is_pad=pp)
  fnx = f(past_target=-pt, past_observed_target=po, past_is_pad=pp)
  # f(-x) == -flip(f(x)) along the quantile axis.
  assert torch.allclose(fnx, -torch.flip(fx, dims=[1]), atol=1e-4)


def test_trajectory_median_equals_naive():
  """ar_u_scheme='median', N=1 feeds the median forward at every AR step, so the
  MEDIAN quantile forecast must match naive AR exactly (both feed the median
  head). The non-median quantiles legitimately differ: an N=1 trajectory is a
  degenerate empirical distribution (all quantiles collapse to the single median
  path), whereas naive reads the model's quantile heads directly."""
  m = _module(**PRESETS["decoder"])
  common = dict(
    prediction_length=16,  # 2 AR steps -> exercises the continuation path
    context_length=40,
    module=m,
    fix_quantile_crossing=False,
    infer_is_positive=False,
    force_flip_invariance=False,
  )
  pt, po, pp = _ctx()
  naive = TimesFMXForecast(ar_method="naive", **common)(
    past_target=pt, past_observed_target=po, past_is_pad=pp
  )
  traj = TimesFMXForecast(
    ar_method="trajectory", ar_num_trajectories=1, ar_u_scheme="median", **common
  )(past_target=pt, past_observed_target=po, past_is_pad=pp)
  med = min(range(m.num_quantiles), key=lambda i: abs(m.quantile_levels[i] - 0.5))
  assert torch.allclose(naive[:, med], traj[:, med], atol=1e-4), (
    (naive[:, med] - traj[:, med]).abs().max()
  )


def test_single_pass_horizon_variants_finite_and_differ():
  m = _module(**PRESETS["decoder"])
  pt, po, pp = _ctx()
  common = dict(prediction_length=16, context_length=40, module=m, ar_method="naive")
  one_patch = TimesFMXForecast(single_pass_horizon=m.patch_size, **common)(
    past_target=pt, past_observed_target=po, past_is_pad=pp
  )
  default = TimesFMXForecast(single_pass_horizon=None, **common)(
    past_target=pt, past_observed_target=po, past_is_pad=pp
  )
  assert torch.isfinite(one_patch).all() and torch.isfinite(default).all()
  assert not torch.allclose(one_patch, default)


def test_all_ar_methods_run():
  pt, po, pp = _ctx()
  for name, flags in PRESETS.items():
    m = _module(**flags)
    methods = [None, "naive", "branch"]
    if flags["predict_next"]:
      methods.append("trajectory")
    for arm in methods:
      f = TimesFMXForecast(
        prediction_length=8,
        context_length=40,
        module=m,
        ar_method=arm,
        ar_num_trajectories=16,
      )
      out = f(past_target=pt, past_observed_target=po, past_is_pad=pp)
      assert out.shape == (2, m.num_quantiles, 8) and torch.isfinite(out).all()
