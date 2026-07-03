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

"""PR 6 parity locks against the released google/timesfm-2.5-200m-pytorch model.

Two guarantees:

1. **Weight parity lock** (fast): a default-flag TimesFMX at 200M dims loads the
   released state dict with ``strict=False`` and ZERO missing backbone keys --
   the only mismatch is the released ``output_projection_quantiles.*`` head,
   which the discrete-head default omits. This is what makes warm-starting from
   the released checkpoint safe.

2. **Warm-start equivalence** (slow, ``--run-slow``): with the continuous
   quantile head on, the state dict matches exactly; a warm-started
   ``TimesFMXForecast`` running naive AR reproduces stock
   ``TimesFM_2p5_200M_torch_module.forecast_naive`` to float tolerance across
   all quantiles and AR steps. This is the strongest correctness check for the
   PR1 module + PR4 forecaster: if it holds, the training code builds the same
   function the released model computes.

Both load real weights from the HF hub (offline-cached in this environment).
"""

import numpy as np
import pytest

_HF_REPO = "google/timesfm-2.5-200m-pytorch"
_QUANTILE_HEAD_PREFIX = "output_projection_quantiles."
_DIMS_200M = dict(d_model=1280, d_ff=1280, num_layers=20, num_heads=16)


def _load_released_state_dict():
  """Fetch the released 200M safetensors (offline cache) as a state dict."""
  pytest.importorskip("safetensors")
  from huggingface_hub import hf_hub_download
  from huggingface_hub.utils import LocalEntryNotFoundError
  from safetensors.torch import load_file

  try:
    path = hf_hub_download(_HF_REPO, "model.safetensors")
  except (LocalEntryNotFoundError, OSError) as e:  # not cached / no network
    pytest.skip(f"released weights unavailable: {e}")
  return load_file(path)


def test_weight_parity_lock_200m():
  """Default-flag (discrete head) TimesFMX at 200M loads released weights with
  zero missing backbone keys; only the released quantile head is unexpected."""
  from timesfm.pretrain import TimesFMXModule

  sd = _load_released_state_dict()
  module = TimesFMXModule(**_DIMS_200M)  # continuous head OFF by default
  result = module.load_state_dict(sd, strict=False)

  assert list(result.missing_keys) == [], (
    f"backbone keys the model needs but the checkpoint lacks: {result.missing_keys}"
  )
  assert all(k.startswith(_QUANTILE_HEAD_PREFIX) for k in result.unexpected_keys), (
    f"unexpected checkpoint keys beyond the quantile head: "
    f"{[k for k in result.unexpected_keys if not k.startswith(_QUANTILE_HEAD_PREFIX)]}"
  )
  assert len(result.unexpected_keys) > 0, (
    "expected the released output_projection_quantiles.* head to be unexpected"
  )


def test_continuous_head_matches_released_keys_exactly_200m():
  """With the continuous quantile head on, keys match the release exactly
  (strict load succeeds) -- the precondition for warm-start equivalence."""
  from timesfm.pretrain import TimesFMXModule

  sd = _load_released_state_dict()
  module = TimesFMXModule(use_continuous_quantile_head=True, **_DIMS_200M)
  # strict=True raises if any key is missing or unexpected.
  module.load_state_dict(sd, strict=True)


@pytest.mark.slow
@pytest.mark.parametrize("horizon", [128, 256, 300])
def test_warm_start_equivalence_to_stock_naive(horizon):
  """A warm-started TimesFMX naive-AR forecast reproduces stock forecast_naive
  to float tolerance for single-patch (128) and multi-step AR (256, 300)."""
  import torch

  from timesfm.pretrain import TimesFMXForecast, TimesFMXModule
  from timesfm.timesfm_2p5.timesfm_2p5_torch import (
    TimesFM_2p5_200M_torch_module,
  )

  sd = _load_released_state_dict()

  stock = TimesFM_2p5_200M_torch_module()
  stock.load_state_dict(sd, strict=True)
  stock.eval()

  # Continuous head ON => identical backbone AND quantile head as the release.
  xmod = TimesFMXModule(
    use_continuous_quantile_head=True,
    norm_mode="revin_causal",
    predict_mean=True,
    causal=True,
    mask_inputs=False,
    predict_next=True,
    **_DIMS_200M,
  )
  xmod.load_state_dict(sd, strict=True)
  xmod.eval()

  context_len = 512
  x = np.sin(2 * np.pi * np.arange(context_len) / 24.0).astype(np.float32)

  # Stock: (horizon, q=10) with col 0 = point/mean, cols 1..9 = quantiles.
  stock_out = stock.forecast_naive(horizon, [x])[0]
  stock_quantiles = stock_out[:, 1:10].T  # (9, horizon)

  fc = TimesFMXForecast(
    module=xmod,
    prediction_length=horizon,
    context_length=context_len,
    ar_method="naive",
    single_pass_horizon=None,
    freeze_stats_in_ar=False,
    infer_is_positive=False,  # do not post-process; compare raw decode
    fix_quantile_crossing=False,
  )
  fc.eval()
  with torch.no_grad():
    tfmx = fc.predict([x])[0]  # (9, horizon), quantile_levels 0.1..0.9

  np.testing.assert_allclose(tfmx, stock_quantiles, rtol=0, atol=1e-5)
