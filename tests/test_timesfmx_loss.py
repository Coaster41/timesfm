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

"""Tests for the dense TimesFMX quantile MTP loss + NMAE val metric (PR 2)."""

import torch

from timesfm.pretrain.loss import NMAEMetric, QuantileMTPLoss


def _ls(target):
  """Zero loc, unit scale (norm_mode='none') matching a target's shape."""
  B, S, _ = target.shape
  return torch.zeros(B, S, 1), torch.ones(B, S, 1)


def test_exact_pinball_single_quantile():
  """q=0.9, pred > target: pinball = (1-q)*|err|."""
  target = torch.tensor([[[2.0]]])  # (1,1,1)
  pred = torch.tensor([[[3.0]]])  # o=1,H=1
  loc, scale = _ls(target)
  loss_fn = QuantileMTPLoss(quantile_levels=(0.9,), predict_mean=False, shift=False)
  out = loss_fn(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=torch.ones(1, 1, dtype=torch.bool),
    observed_mask=torch.ones(1, 1, 1, dtype=torch.bool),
    sample_id=torch.ones(1, 1, dtype=torch.long),
  )
  # err = 2-3 = -1 -> max(0.9*-1, -0.1*-1) = 0.1
  assert torch.isclose(out, torch.tensor(0.1), atol=1e-6)


def test_mean_head_adds_mae_term():
  """predict_mean with mean_head='mae' adds |target - mean_head| to pinball."""
  # pred (1,1,o*H) with o=1, H=2: [mean=5.0, q0.5=3.0]
  pred = torch.tensor([[[5.0, 3.0]]])
  target = torch.tensor([[[2.0]]])
  loc, scale = _ls(target)
  loss_fn = QuantileMTPLoss(
    quantile_levels=(0.5,), predict_mean=True, shift=False, mean_head="mae"
  )
  out = loss_fn(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=torch.ones(1, 1, dtype=torch.bool),
    observed_mask=torch.ones(1, 1, 1, dtype=torch.bool),
    sample_id=torch.ones(1, 1, dtype=torch.long),
  )
  # pinball q0.5: 0.5*|2-3| = 0.5 ; mean mae: |2-5| = 3 ; total = 3.5
  assert torch.isclose(out, torch.tensor(3.5), atol=1e-6)


def test_shift_alignment_npt2():
  """shift=False (current) and shift=True (next) select different windows."""
  target = torch.tensor([[[10.0], [20.0], [30.0], [40.0]]])  # (1,4,1)
  # o = npt*p = 2, H=1 ; predictions are all zero.
  pred = torch.zeros(1, 4, 2)
  loc, scale = _ls(target)
  pm = torch.ones(1, 4, dtype=torch.bool)
  om = torch.ones(1, 4, 1, dtype=torch.bool)
  sid = torch.ones(1, 4, dtype=torch.long)
  common = dict(
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=pm,
    observed_mask=om,
    sample_id=sid,
  )
  cur = QuantileMTPLoss(quantile_levels=(0.5,), predict_mean=False, shift=False)(
    pred=pred, **common
  )
  nxt = QuantileMTPLoss(quantile_levels=(0.5,), predict_mean=False, shift=True)(
    pred=pred, **common
  )
  # current: windows (10,20)(20,30)(30,40) -> 0.5*150/6 = 12.5
  assert torch.isclose(cur, torch.tensor(12.5), atol=1e-6)
  # next: sources 0,1 -> windows (20,30)(30,40) -> 0.5*120/4 = 15.0
  assert torch.isclose(nxt, torch.tensor(15.0), atol=1e-6)


def test_pad_boundary_partial_window_exclusion():
  """A window straddling the real->pad boundary keeps only its valid offset;
  the huge value parked at the pad position must not enter the loss.

  Dense analog of test_reduce_loss_excludes_sample_boundary_windows.
  """
  # sample_id [1,1,1,0,0,0]; p=1, npt=2, current-token.
  target = torch.tensor([[[1.0], [1.0], [1.0], [1000.0], [0.0], [0.0]]])
  pred = torch.zeros(1, 6, 2)  # o=2, H=1
  loc, scale = _ls(target)
  pm = torch.ones(1, 6, dtype=torch.bool)
  om = torch.ones(1, 6, 1, dtype=torch.bool)
  sid = torch.tensor([[1, 1, 1, 0, 0, 0]])
  out = QuantileMTPLoss(quantile_levels=(0.5,), predict_mean=False, shift=False)(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=pm,
    observed_mask=om,
    sample_id=sid,
  )
  # active offsets: w0[1,1] w1[1,1] w2[1,0] (t=1000 excluded), w3/w4 no valid
  # source. losses 0.5*1 x5, denom 5 -> 0.5. Blows to ~100 if not excluded.
  assert torch.isclose(out, torch.tensor(0.5), atol=1e-6)


def test_loss_positions_all_vs_prediction():
  """'all' trains every valid target patch; 'prediction' only the pm window."""
  target = torch.tensor([[[10.0], [20.0], [30.0], [40.0]]])
  pred = torch.zeros(1, 4, 1)  # npt=1 -> o=1, H=1
  loc, scale = _ls(target)
  pm = torch.tensor([[False, False, True, True]])
  om = torch.ones(1, 4, 1, dtype=torch.bool)
  sid = torch.ones(1, 4, dtype=torch.long)
  common = dict(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    observed_mask=om,
    sample_id=sid,
  )
  all_ = QuantileMTPLoss(
    quantile_levels=(0.5,),
    predict_mean=False,
    shift=False,
    loss_positions="all",
  )(prediction_mask=pm, **common)
  pred_ = QuantileMTPLoss(
    quantile_levels=(0.5,),
    predict_mean=False,
    shift=False,
    loss_positions="prediction",
  )(prediction_mask=pm, **common)
  # all: 0.5*(10+20+30+40)/4 = 12.5 ; prediction: 0.5*(30+40)/2 = 17.5
  assert torch.isclose(all_, torch.tensor(12.5), atol=1e-6)
  assert torch.isclose(pred_, torch.tensor(17.5), atol=1e-6)


def test_nmae_metric_basic():
  """NMAE = sum|pred-tgt| / sum|tgt| over prediction positions, median head."""
  # S=2, p=1, shift=True. median head predicts pos1 from pos0.
  # Q=1 (median), predict_mean=False -> H=1, o=1.
  pred = torch.tensor([[[3.0], [0.0]]])  # source pos0 emits 3.0
  target = torch.tensor([[[0.0], [5.0]]])
  loc, scale = _ls(target)
  pm = torch.tensor([[False, True]])
  om = torch.ones(1, 2, 1, dtype=torch.bool)
  sid = torch.ones(1, 2, dtype=torch.long)
  metric = NMAEMetric(quantile_levels=(0.5,), predict_mean=False, shift=True)
  out = metric(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=pm,
    observed_mask=om,
    sample_id=sid,
  )
  # pred@pos0=3 vs tgt@pos1=5 -> |3-5| / |5| = 0.4
  assert torch.isclose(out, torch.tensor(0.4), atol=1e-6)


def test_no_nan_on_all_pad_row():
  """revin early positions / all-pad rows must not yield NaN."""
  target = torch.randn(1, 4, 2)
  pred = torch.randn(1, 4, 2 * 10)  # o=2, H=10 (mean + 9 q)
  loc, scale = torch.zeros(1, 4, 1), torch.ones(1, 4, 1)
  out = QuantileMTPLoss(shift=True)(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=torch.zeros(1, 4, dtype=torch.bool),
    observed_mask=torch.ones(1, 4, 2, dtype=torch.bool),
    sample_id=torch.zeros(1, 4, dtype=torch.long),  # all pad
  )
  assert torch.isfinite(out)


def _pretrain_and_batch(loss_scale):
  """A tiny TimesFMXPretrain plus a synthetic packed batch it can forward."""
  from timesfm.pretrain import TimesFMXModule, TimesFMXPretrain

  torch.manual_seed(0)
  module = TimesFMXModule(
    patch_size=4,
    num_predict_token=2,
    max_seq_len=64,
    d_model=32,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    norm_mode="revin_causal",
    causal=True,
    mask_inputs=False,
    predict_next=True,
  )
  model = TimesFMXPretrain(
    module=module,
    min_patches=2,
    min_mask_ratio=0.15,
    max_mask_ratio=0.5,
    max_dim=1,
    num_training_steps=10,
    num_warmup_steps=1,
    loss_func=QuantileMTPLoss(shift=True, loss_positions="all"),
    loss_scale=loss_scale,
  )
  model.log = lambda *a, **k: None  # detach from any Trainer for a unit call
  B, S, p = 2, 6, 4
  batch = dict(
    target=torch.randn(B, S, p),
    observed_mask=torch.ones(B, S, p, dtype=torch.bool),
    sample_id=torch.ones(B, S, dtype=torch.long),
    time_id=torch.arange(S)[None].repeat(B, 1),
    variate_id=torch.zeros(B, S, dtype=torch.long),
    prediction_mask=torch.zeros(B, S, dtype=torch.bool),
  )
  batch["prediction_mask"][:, -2:] = True
  return model, batch


def test_loss_scale_default_is_50():
  import inspect

  from timesfm.pretrain import TimesFMXPretrain

  assert inspect.signature(TimesFMXPretrain).parameters["loss_scale"].default == 50.0


def test_loss_scale_multiplies_backprop_loss():
  """training_step returns loss_func output * loss_scale."""
  model, batch = _pretrain_and_batch(loss_scale=50.0)
  with torch.no_grad():
    preds, target, loc, scale = model(**batch)
    raw = model.hparams.loss_func(
      **model._loss_inputs(preds, target, loc, scale, batch)
    )
    scaled = model.training_step(batch, 0)
  assert torch.isfinite(scaled)
  torch.testing.assert_close(scaled, raw * 50.0)

  # a different scale factor multiplies linearly, and the raw loss is unchanged.
  model2, batch2 = _pretrain_and_batch(loss_scale=1.0)
  with torch.no_grad():
    unscaled = model2.training_step(batch2, 0)
    preds2, target2, loc2, scale2 = model2(**batch2)
    raw2 = model2.hparams.loss_func(
      **model2._loss_inputs(preds2, target2, loc2, scale2, batch2)
    )
  torch.testing.assert_close(unscaled, raw2)
