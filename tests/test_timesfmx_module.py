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

"""Tests for TimesFMXModule (PR 1): key parity, forward shapes, norm modes."""

import itertools

import pytest
import torch

from timesfm.pretrain.module import TimesFMXModule
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module


def _batch(B=2, S=6, p=4, pred_patches=2, device="cpu"):
  """A synthetic MoiraiX-contract batch, one univariate series per row."""
  torch.manual_seed(0)
  target = torch.randn(B, S, p, device=device)
  observed_mask = torch.ones(B, S, p, dtype=torch.bool, device=device)
  sample_id = torch.ones(B, S, dtype=torch.long, device=device)
  # last row has a trailing pad patch
  sample_id[-1, -1] = 0
  time_id = torch.arange(S, device=device)[None].repeat(B, 1)
  variate_id = torch.zeros(B, S, dtype=torch.long, device=device)
  prediction_mask = torch.zeros(B, S, dtype=torch.bool, device=device)
  prediction_mask[:, -pred_patches:] = True
  return dict(
    target=target,
    observed_mask=observed_mask,
    sample_id=sample_id,
    time_id=time_id,
    variate_id=variate_id,
    prediction_mask=prediction_mask,
  )


def test_key_parity_with_reference_200m():
  """Default-flag TimesFMX at 200M dims must be a state-dict superset of the
  released module, differing only by output_projection_quantiles.*"""
  ref = TimesFM_2p5_200M_torch_module()
  x = TimesFMXModule(
    d_model=1280, d_ff=1280, num_layers=20, num_heads=16
  )  # continuous head off by default
  ref_keys = set(ref.state_dict().keys())
  x_keys = set(x.state_dict().keys())
  missing = ref_keys - x_keys
  assert missing == {
    k for k in ref_keys if k.startswith("output_projection_quantiles.")
  }, missing
  # with the continuous head on, keys match exactly.
  x2 = TimesFMXModule(
    d_model=1280,
    d_ff=1280,
    num_layers=20,
    num_heads=16,
    use_continuous_quantile_head=True,
  )
  assert set(x2.state_dict().keys()) == ref_keys


def test_shapes_all_presets():
  """Forward emits (B, S, o*H), finite, for every causal x mask_inputs x
  predict_next combination and both non-trivial norm modes."""
  B, S, p, npt = 2, 6, 4, 2
  batch = _batch(B=B, S=S, p=p)
  for causal, mask_inputs, predict_next, norm_mode in itertools.product(
    [True, False], [True, False], [True, False], ["revin_causal", "context_std"]
  ):
    m = TimesFMXModule(
      patch_size=p,
      num_predict_token=npt,
      max_seq_len=S,
      d_model=32,
      d_ff=32,
      num_layers=2,
      num_heads=4,
      causal=causal,
      mask_inputs=mask_inputs,
      predict_next=predict_next,
      norm_mode=norm_mode,
    )
    preds, target, loc, scale = m(**batch)
    H = m.num_heads_out
    assert preds.shape == (B, S, npt * p * H)
    assert loc.shape == (B, S, 1) and scale.shape == (B, S, 1)
    assert torch.isfinite(preds).all()
    assert torch.isfinite(loc).all() and torch.isfinite(scale).all()


def test_mask_encoding_gated_by_flag():
  with_mask = TimesFMXModule(d_model=16, d_ff=16, num_layers=1, mask_inputs=True)
  without = TimesFMXModule(d_model=16, d_ff=16, num_layers=1, mask_inputs=False)
  assert any("mask_encoding" in k for k in with_mask.state_dict())
  assert not any("mask_encoding" in k for k in without.state_dict())


def test_scale_prefix_ratio_excludes_late_positions():
  """context_std with scale_prefix_ratio=0.3 must compute stats only from
  entries whose time_id < ceil(0.3 * row_len)."""
  B, S, p = 1, 10, 1
  target = torch.arange(S, dtype=torch.float32).view(B, S, p)
  observed_mask = torch.ones(B, S, p, dtype=torch.bool)
  sample_id = torch.ones(B, S, dtype=torch.long)
  time_id = torch.arange(S)[None]
  variate_id = torch.zeros(B, S, dtype=torch.long)
  prediction_mask = torch.zeros(B, S, dtype=torch.bool)

  m = TimesFMXModule(
    patch_size=p,
    num_predict_token=1,
    max_seq_len=S,
    d_model=16,
    d_ff=16,
    num_layers=1,
    num_heads=4,
    norm_mode="context_std",
    scale_prefix_ratio=0.3,
  )
  _, _, loc, scale = m(
    target, observed_mask, sample_id, time_id, variate_id, prediction_mask
  )
  # cutoff = ceil(0.3 * 10) = 3 -> entries with time_id in {0,1,2} == values 0,1,2
  expected_mu = torch.tensor([0.0, 1.0, 2.0]).mean()
  assert torch.allclose(loc[0, 0, 0], expected_mu, atol=1e-5)


def test_pad_rows_do_not_produce_nan():
  """A fully-padded row (all sample_id==0) must not yield NaN outputs."""
  B, S, p = 1, 4, 2
  batch = _batch(B=B, S=S, p=p, pred_patches=1)
  batch["sample_id"] = torch.zeros(B, S, dtype=torch.long)  # entirely pad
  m = TimesFMXModule(
    patch_size=p,
    num_predict_token=1,
    max_seq_len=S,
    d_model=16,
    d_ff=16,
    num_layers=2,
    num_heads=4,
  )
  preds, *_ = m(**batch)
  assert torch.isfinite(preds).all()
