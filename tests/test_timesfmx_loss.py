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


def test_loss_clamp_default_is_50():
  import inspect

  assert inspect.signature(QuantileMTPLoss).parameters["loss_clamp"].default == 50.0


def test_loss_clamp_caps_spiky_positions():
  """A flat-patch spike (tiny scale -> huge normalized target) is capped at
  loss_clamp; the same batch is unbounded when loss_clamp=None."""
  B, S, p, Q = 1, 3, 2, 9
  H = Q + 1  # + mean head
  o = p  # npt=1
  torch.manual_seed(0)
  pred = torch.randn(B, S, o * H)
  target = torch.randn(B, S, p)
  # one position gets a near-zero scale -> its normalized target explodes.
  loc = torch.zeros(B, S, 1)
  scale = torch.ones(B, S, 1)
  scale[0, 1, 0] = 1e-5  # flat-patch style tiny scale at position 1
  common = dict(
    pred=pred,
    target=target,
    loc=loc,
    scale=scale,
    prediction_mask=torch.ones(B, S, dtype=torch.bool),
    observed_mask=torch.ones(B, S, p, dtype=torch.bool),
    sample_id=torch.ones(B, S, dtype=torch.long),
  )
  unbounded = QuantileMTPLoss(shift=False, loss_positions="all", loss_clamp=None)(
    **common
  )
  clamped = QuantileMTPLoss(shift=False, loss_positions="all", loss_clamp=50.0)(
    **common
  )
  assert unbounded > 1e3, f"expected a large spike, got {unbounded}"
  assert clamped <= 50.0 + 1e-4, f"clamp did not cap the loss: {clamped}"


def test_loss_clamp_noop_when_below_threshold():
  """When all positions are well under the clamp, it must not change the loss."""
  B, S, p, Q = 2, 4, 2, 9
  H = Q + 1
  torch.manual_seed(1)
  common = dict(
    pred=0.1 * torch.randn(B, S, p * H),
    target=0.1 * torch.randn(B, S, p),
    loc=torch.zeros(B, S, 1),
    scale=torch.ones(B, S, 1),
    prediction_mask=torch.ones(B, S, dtype=torch.bool),
    observed_mask=torch.ones(B, S, p, dtype=torch.bool),
    sample_id=torch.ones(B, S, dtype=torch.long),
  )
  a = QuantileMTPLoss(shift=False, loss_positions="all", loss_clamp=None)(**common)
  b = QuantileMTPLoss(shift=False, loss_positions="all", loss_clamp=50.0)(**common)
  assert a < 50.0
  torch.testing.assert_close(a, b)


def test_masked_nonfinite_target_stays_finite():
  """A non-finite target at a MASKED-OUT position must not NaN the loss.

  Regression for the epoch-2 collapse: `loss * mask` computes nan * 0 == nan
  (loss_clamp does NOT strip nan), poisoning the batch scalar and, via
  backward, permanently corrupting the weights. Here position 1's target is
  nan/inf but unobserved, so it must contribute nothing and the loss must
  equal the same batch without the bad position.
  """
  for bad in (float("nan"), float("inf"), float("-inf")):
    # S=2, p=1, npt=1, shift=False. Pos 0 valid+observed+predicted; pos 1 has a
    # bad target but observed_mask=False -> masked out of the loss.
    pred = torch.tensor([[[3.0, 3.0], [3.0, 3.0]]])  # o=1, H=2 (mean+q0.5)
    target = torch.tensor([[[2.0], [bad]]])
    loc, scale = _ls(target)
    common = dict(
      pred=pred,
      target=target,
      loc=loc,
      scale=scale,
      prediction_mask=torch.ones(1, 2, dtype=torch.bool),
      observed_mask=torch.tensor([[[True], [False]]]),
      sample_id=torch.ones(1, 2, dtype=torch.long),
    )
    loss_fn = QuantileMTPLoss(
      quantile_levels=(0.5,), predict_mean=True, shift=False, mean_head="mae"
    )
    out = loss_fn(**common)
    assert torch.isfinite(out), bad

    # Reference: replace the bad target with an ordinary value -> same result,
    # because the position is masked either way.
    ref_target = torch.tensor([[[2.0], [7.0]]])
    ref = loss_fn(**{**common, "target": ref_target})
    torch.testing.assert_close(out, ref)
