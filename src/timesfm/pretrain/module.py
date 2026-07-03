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

"""Trainable TimesFM-style module with MoiraiX behavioral levers ("TimesFMX")."""

from typing import Optional

import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from .. import configs
from ..torch import dense, transformer, util


class TimesFMXModule(nn.Module, PyTorchModelHubMixin):
  """TimesFM 2.5 backbone, trainable, with orthogonal behavioral flags.

  Flags (serialized to config.json via the hub mixin; see MoiraiXModule for the
  reference semantics):
    causal:        causal vs bidirectional attention.
    mask_inputs:   replace prediction-window tokens with a learned embedding
                   (embedding only exists when True -> checkpoint key parity).
    predict_next:  next-token objective (loss shifts +1) vs current-token.
    num_predict_token: patches predicted per position (output_patch_len // patch).
    predict_mean:  prepend a mean head at index 0 (TimesFM layout).
    norm_mode:     "revin_causal" (TimesFM per-patch running stats) |
                   "context_std" (Moirai one loc/scale per row) | "none".
    train_scale_full_observed: stats may include prediction window, training only.
    scale_prefix_ratio: stats restricted to first X of each row's valid patches.
  """

  def __init__(
    self,
    patch_size: int = 32,
    num_predict_token: int = 4,
    max_seq_len: int = 512,  # in patches; PadCollate max_length
    d_model: int = 1280,
    d_ff: int = 1280,
    num_layers: int = 20,
    num_heads: int = 16,
    quantile_levels: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    predict_mean: bool = True,
    output_quantile_len: int = 1024,
    use_continuous_quantile_head: bool = False,  # create + train the os-head
    causal: bool = True,
    mask_inputs: bool = False,
    predict_next: bool = True,
    norm_mode: str = "revin_causal",
    train_scale_full_observed: bool = False,
    scale_prefix_ratio: Optional[float] = None,
    min_scale: float = 1e-5,
  ):
    super().__init__()
    assert norm_mode in ("revin_causal", "context_std", "none")
    self.patch_size = patch_size
    self.num_predict_token = num_predict_token
    self.max_seq_len = max_seq_len
    self.quantile_levels = tuple(quantile_levels)
    self.num_quantiles = len(quantile_levels)
    self.predict_mean = predict_mean
    self.num_heads_out = self.num_quantiles + int(predict_mean)  # H
    self.o = num_predict_token * patch_size
    self.causal = causal
    self.mask_inputs = mask_inputs
    self.predict_next = predict_next
    self.norm_mode = norm_mode
    self.train_scale_full_observed = train_scale_full_observed
    self.scale_prefix_ratio = scale_prefix_ratio
    self.min_scale = min_scale
    self.use_continuous_quantile_head = use_continuous_quantile_head

    xf_cfg = configs.TransformerConfig(
      model_dims=d_model,
      hidden_dims=d_ff,
      num_heads=num_heads,
      attention_norm="rms",
      feedforward_norm="rms",
      qk_norm="rms",
      use_bias=False,
      use_rotary_position_embeddings=True,
      ff_activation="swish",
      fuse_qkv=True,
    )
    # NB: submodule names match TimesFM_2p5_200M_torch_module for key parity.
    self.tokenizer = dense.ResidualBlock(
      configs.ResidualBlockConfig(
        input_dims=2 * patch_size,
        hidden_dims=d_model,
        output_dims=d_model,
        use_bias=True,
        activation="swish",
      )
    )
    self.stacked_xf = nn.ModuleList(
      [transformer.Transformer(xf_cfg) for _ in range(num_layers)]
    )
    self.output_projection_point = dense.ResidualBlock(
      configs.ResidualBlockConfig(
        input_dims=d_model,
        hidden_dims=d_model,
        output_dims=self.o * self.num_heads_out,
        use_bias=False,
        activation="swish",
      )
    )
    if use_continuous_quantile_head:
      self.output_projection_quantiles = dense.ResidualBlock(
        configs.ResidualBlockConfig(
          input_dims=d_model,
          hidden_dims=d_model,
          output_dims=output_quantile_len * self.num_heads_out,
          use_bias=False,
          activation="swish",
        )
      )
    if mask_inputs:
      self.mask_encoding = nn.Embedding(1, d_model)

  # ---------------- normalization ----------------
  def _stats_mask(self, observed_mask, sample_id, time_id, prediction_mask):
    """(B,S,p) bool: which entries may inform the normalization statistics."""
    stats_obs = observed_mask & (sample_id > 0).unsqueeze(-1)
    if not (self.train_scale_full_observed and self.training):
      stats_obs = stats_obs & ~prediction_mask.unsqueeze(-1)
    if self.scale_prefix_ratio is not None:
      row_len = (sample_id > 0).sum(-1, keepdim=True)  # (B,1)
      cutoff = torch.ceil(row_len * self.scale_prefix_ratio).clamp(min=1)
      stats_obs = stats_obs & (time_id < cutoff).unsqueeze(-1)
    return stats_obs

  def _compute_loc_scale(self, target, stats_obs):
    """Returns per-position (loc, scale), each (B, S, 1)."""
    B, S, p = target.shape
    if self.norm_mode == "none":
      return (
        torch.zeros(B, S, 1, device=target.device, dtype=target.dtype),
        torch.ones(B, S, 1, device=target.device, dtype=target.dtype),
      )
    if self.norm_mode == "context_std":
      obs = stats_obs.to(target.dtype)
      n = obs.sum(dim=(-1, -2)).clamp(min=1.0)  # (B,)
      mu = (target * obs).sum(dim=(-1, -2)) / n
      var = (((target - mu[:, None, None]) ** 2) * obs).sum(dim=(-1, -2)) / n
      sigma = var.sqrt().clamp(min=self.min_scale)
      return (
        mu[:, None, None].expand(B, S, 1).contiguous(),
        sigma[:, None, None].expand(B, S, 1).contiguous(),
      )
    # revin_causal: TimesFM running stats, prediction/pad/missing excluded.
    n = torch.zeros(B, device=target.device, dtype=target.dtype)
    mu = torch.zeros(B, device=target.device, dtype=target.dtype)
    sigma = torch.zeros(B, device=target.device, dtype=target.dtype)
    locs, scales = [], []
    for i in range(S):
      (n, mu, sigma), _ = util.update_running_stats(
        n, mu, sigma, target[:, i], ~stats_obs[:, i]
      )
      locs.append(mu)
      scales.append(sigma)
    loc = torch.stack(locs, dim=1).unsqueeze(-1)
    scale = torch.stack(scales, dim=1).unsqueeze(-1).clamp(min=self.min_scale)
    return loc, scale

  # ---------------- forward (training / dense) ----------------
  def forward(
    self,
    target,
    observed_mask,
    sample_id,
    time_id,
    variate_id,
    prediction_mask,
    stats_prediction_mask=None,
  ):
    """MoiraiX batch contract in; returns (preds, target, loc, scale).

    preds: (B, S, o * H) in position-normalized space, TimesFM (o, H) layout.
    loc/scale: (B, S, 1) per-position stats (constant per row for context_std).
    stats_prediction_mask: optional override used ONLY by the normalization
      stats (the forecaster's freeze_stats_in_ar lever); defaults to
      prediction_mask.
    """
    B, S, p = target.shape
    stats_obs = self._stats_mask(
      observed_mask,
      sample_id,
      time_id,
      prediction_mask if stats_prediction_mask is None else stats_prediction_mask,
    )
    loc, scale = self._compute_loc_scale(target, stats_obs)

    scaled = (target - loc) / scale
    masks = ~observed_mask | (sample_id == 0).unsqueeze(-1)  # True = invalid
    scaled = torch.where(masks, 0.0, scaled)  # TimesFM convention
    tok_in = torch.cat([scaled, masks.to(scaled.dtype)], dim=-1)
    h = self.tokenizer(tok_in)
    if self.mask_inputs:
      h = torch.where(prediction_mask.unsqueeze(-1), self.mask_encoding.weight, h)

    valid = sample_id > 0  # (B,S)
    attn = valid[:, None, None, :] & valid[:, None, :, None]
    idx = torch.arange(S, device=target.device)
    if self.causal:
      attn = attn & (idx[None, None, :, None] >= idx[None, None, None, :])
    # Guarantee no query row is fully masked: pad positions attend to
    # themselves. Otherwise softmax over an all-masked row emits NaN, which
    # (NaN*0=NaN) would poison the masked-mean loss. These self-attended pad
    # outputs are dropped by the loss's sample_id masking.
    eye = torch.eye(S, dtype=torch.bool, device=target.device)[None, None]
    attn = attn | eye

    for layer in self.stacked_xf:
      h, _ = layer(h, patch_mask=~valid, attn_mask=attn, positions=time_id)

    preds = self.output_projection_point(h)  # (B,S,o*H)
    return preds, target, loc, scale
