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

"""PR 6 transform smoke: the patch/mask/pack pipeline built by
``TimesFMXPretrain._build_transform`` turns a raw univariate GluonTS-style
entry into the packed seq_fields the module consumes, with correct shapes /
dtypes and finite (imputed) CPM fills wherever ``observed_mask`` is False."""

import numpy as np
import torch

from timesfm.pretrain import QuantileMTPLoss, TimesFMXModule, TimesFMXPretrain

PATCH_SIZE = 4
MAX_SEQ_LEN = 64


def _pretrain(**overrides):
  """A tiny TimesFMXPretrain (default TimesFM-recipe flags) for transform tests."""
  torch.manual_seed(0)
  module = TimesFMXModule(
    patch_size=PATCH_SIZE,
    num_predict_token=2,
    max_seq_len=MAX_SEQ_LEN,
    d_model=32,
    d_ff=32,
    num_layers=2,
    num_heads=4,
    norm_mode="revin_causal",
    causal=True,
    mask_inputs=False,
    predict_next=True,
  )
  kwargs = dict(
    module=module,
    min_patches=2,
    min_mask_ratio=0.15,
    max_mask_ratio=0.5,
    max_dim=1,
    num_training_steps=10,
    num_warmup_steps=1,
    # exercise CPM (contiguous patch masking) so some tokens are unobserved.
    cpm_c_mask_max=4,
    cpm_p_mask_max=0.0,
    loss_func=QuantileMTPLoss(shift=True, loss_positions="all"),
  )
  kwargs.update(overrides)
  return TimesFMXPretrain(**kwargs)


def _entry(length=200, freq="H"):
  """A raw univariate data entry (target as a (dim=1, length) np.ndarray,
  the GluonTS/uni2ts convention consumed by SampleDimension)."""
  rng = np.random.default_rng(0)
  return dict(
    target=rng.standard_normal((1, length)).astype(np.float32),
    start=np.asarray(np.datetime64("2020-01-01T00:00")),
    freq=freq,
    item_id="item_1",
  )


def test_build_transform_fields_shapes_dtypes():
  model = _pretrain()
  transform = model.train_transform_map["default"]()
  out = transform(_entry())

  # every packed seq field is present
  for field in TimesFMXPretrain.seq_fields:
    assert field in out, f"missing seq field {field}"

  target = np.asarray(out["target"])
  observed = np.asarray(out["observed_mask"])
  pred_mask = np.asarray(out["prediction_mask"])
  time_id = np.asarray(out["time_id"])
  variate_id = np.asarray(out["variate_id"])

  # patched to (num_patches, patch_size); univariate => variate_id all zero
  assert target.ndim == 2 and target.shape[-1] == PATCH_SIZE
  assert observed.shape == target.shape
  num_patches = target.shape[0]
  assert num_patches <= MAX_SEQ_LEN
  assert pred_mask.shape == (num_patches,)
  assert time_id.shape == (num_patches,)
  assert variate_id.shape == (num_patches,)

  assert observed.dtype == bool
  assert pred_mask.dtype == bool
  assert np.all(variate_id == 0)
  # some positions are flagged for prediction
  assert pred_mask.any()


def test_cpm_fills_are_finite_where_unobserved():
  # force CPM to mask whole patches so observed_mask has False entries.
  model = _pretrain(cpm_c_mask_max=4, cpm_p_mask_max=0.0)
  transform = model.train_transform_map["default"]()
  out = transform(_entry())

  target = np.asarray(out["target"], dtype=np.float32)
  observed = np.asarray(out["observed_mask"])

  # the whole (imputed) target must be finite -- CPM fills never leave NaN/inf.
  assert np.all(np.isfinite(target)), "imputed target has non-finite fills"

  # if any position is unobserved, its fill is still finite (CausalMean impute)
  if not observed.all():
    assert np.all(np.isfinite(target[~observed]))


def test_on_after_backward_zeros_nonfinite_grads():
  """DDP-safe NaN guard: any non-finite grad zeroes the whole step's grads.

  Regression for the epoch-2 collapse. A non-finite gradient survives
  norm-based clipping (nan norm -> nan coeff) and corrupts the weights; the
  guard neutralizes the step instead. (Returning None from training_step to
  skip the batch is unsupported under DDP, which is what this replaces.)
  """
  m = _pretrain()
  ps = [p for p in m.parameters() if p.requires_grad]

  # Healthy grads with two poisoned entries -> everything zeroed, all finite.
  for p in ps:
    p.grad = torch.ones_like(p)
  ps[0].grad.view(-1)[0] = float("nan")
  ps[min(3, len(ps) - 1)].grad.view(-1)[0] = float("inf")
  m.on_after_backward()
  assert all(torch.isfinite(p.grad).all() for p in ps)
  assert all((p.grad == 0).all() for p in ps)

  # All-finite grads must be left untouched (no needless zeroing).
  for p in ps:
    p.grad = torch.ones_like(p)
  m.on_after_backward()
  assert all((p.grad == 1).all() for p in ps)
