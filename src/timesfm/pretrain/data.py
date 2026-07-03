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

"""Resilient dataset wrapper for univariate TimesFMX training."""

import numpy as np
from torch.utils.data import Dataset


class ResilientDataset(Dataset):
  """Wrap a (Concat)Dataset so a per-item failure resamples a fresh GLOBAL
  index instead of hard-failing the worker.

  Why this is needed: uni2ts ``TimeSeriesDataset.__getitem__`` retries a failed
  draw only *within its own sub-dataset*. Training a univariate model
  (``max_dim=1``) on a mixed corpus (e.g. gift_eval_pretrain_moirai2) draws some
  sub-datasets whose series are all too short to crop/mask into >=2 patches, so
  those draws exhaust the inner retries and raise. MoiraiX avoids this by packing
  up to ``max_dim=128`` variates, which lengthens the flattened sequence even for
  short-time multivariate series; the univariate path cannot. Redrawing a fresh
  global index here crosses dataset boundaries and skips the entirely-short
  sub-datasets gracefully (they contribute ~12% of the sampling weight on that
  mixture). The last attempt is left to raise so genuine bugs still surface.
  """

  def __init__(self, dataset: Dataset, max_resamples: int = 100):
    self.dataset = dataset
    self.max_resamples = max_resamples

  def __len__(self) -> int:
    return len(self.dataset)

  def __getitem__(self, idx):
    for _ in range(self.max_resamples):
      try:
        return self.dataset[idx]
      except (ValueError, IndexError, RuntimeError):
        idx = int(np.random.randint(len(self.dataset)))
    return self.dataset[idx]

  def __getattr__(self, name):
    # Proxy attributes (dataset_weight, num_ts, ...) to the wrapped dataset.
    # Must raise AttributeError (not KeyError) when ``dataset`` is not set yet:
    # during unpickling in a spawned DataLoader worker, pickle probes for
    # attributes (``__setstate__`` etc.) *before* ``dataset`` is restored, and
    # relies on AttributeError to fall back to default state restoration. A
    # KeyError here instead kills every worker with `KeyError: 'dataset'`.
    try:
      dataset = self.__dict__["dataset"]
    except KeyError as e:
      raise AttributeError(name) from e
    return getattr(dataset, name)
