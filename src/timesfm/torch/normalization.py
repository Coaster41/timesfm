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

"""Normalization layers for TimesFM."""

import torch
from torch import nn


class RMSNorm(nn.Module):
  """RMS normalization."""

  def __init__(
      self,
      num_features: int,
      *,
      epsilon: float = 1e-6,
  ):
    super().__init__()
    # ones init, NOT zeros: the forward multiplies `normed * scale` directly
    # (official-checkpoint convention, which stores ~1.x values), so a zeros
    # init makes every norm output exactly 0 at from-scratch init. That
    # freezes q/k (and both residual-branch gates) at an exact saddle point --
    # grad(scale_q) ~ k = 0 and vice versa -- so the whole transformer trains
    # as the identity function forever (verified: all 66 scales still 0.0
    # after 56k steps in timesfmx_baseline_4). Checkpoint loading overwrites
    # this init, so warm-start behavior is unchanged.
    self.scale = nn.Parameter(torch.ones(num_features))
    self.num_features = num_features
    self.epsilon = epsilon

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    var = torch.mean(torch.square(inputs), dim=-1, keepdim=True)
    normed_inputs = inputs * torch.rsqrt(var + self.epsilon)
    normed_inputs = normed_inputs * self.scale
    return normed_inputs
