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

"""Lightning training wrapper for TimesFMXModule.

Port of uni2ts ``MoiraiXPretrain`` (src/uni2ts/model/moiraix/pretrain.py). The
entire proven transform chain and optimizer skeleton carry over; the model is
dense univariate (``max_dim=1``) and the module now returns
``(preds, target, loc, scale)`` which the dense loss/metric consume directly.
"""

import warnings
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Optional

import lightning as L
import numpy as np
import torch
from torch import nn

from uni2ts.optim import SchedulerType, get_scheduler
from uni2ts.transform import (
  AddObservedMask,
  AddTimeIndex,
  AddVariateIndex,
  CausalMeanImputation,
  ContiguousPatchMasking,
  ContiguousPatchPrediction,
  DefaultPatchSizeConstraints,
  ExtendMask,
  FlatPackCollection,
  FlatPackFields,
  GetPatchSize,
  Identity,
  ImputeTimeSeries,
  MaskedPrediction,
  PackFields,
  PatchCrop,
  Patchify,
  SampleDimension,
  SelectFields,
  Transformation,
  ZScoreSampleFilter,
)

from .loss import NMAEMetric, QuantileMTPLoss
from .module import TimesFMXModule


class TimesFMXPretrain(L.LightningModule):
  #: Module class instantiated from ``module_kwargs``.
  module_class: type = TimesFMXModule

  seq_fields: tuple[str, ...] = (
    "target",
    "observed_mask",
    "time_id",
    "variate_id",
    "prediction_mask",
  )
  pad_func_map: dict[str, Callable[[Sequence[int], np.dtype], np.ndarray]] = {
    "target": np.zeros,
    "observed_mask": np.zeros,
    "time_id": np.zeros,
    "variate_id": np.zeros,
    "prediction_mask": np.zeros,
  }

  def __init__(
    self,
    min_patches: int,
    min_mask_ratio: float,
    max_mask_ratio: float,
    max_dim: int,
    num_training_steps: int,
    num_warmup_steps: int,
    module_kwargs: Optional[dict[str, Any]] = None,
    module: Optional[TimesFMXModule] = None,
    patch_mask_ratio: float = 0.0,
    cpm_c_mask_max: int = 4,
    cpm_p_mask_max: float = 0.0,
    cpm_pred_c_mask_max: int = 4,
    cpm_pred_p_mask_max: float = 0.0,
    cpm_pred_p_fixed: Optional[float] = None,
    zscore_filter_prefix_ratio: Optional[float] = None,
    zscore_filter_threshold: float = 6.0,
    zscore_filter_max_frac_exceed: float = 0.01,
    num_samples: int = 100,
    beta1: float = 0.9,
    beta2: float = 0.98,
    loss_func: Optional[QuantileMTPLoss] = None,
    val_metric: Optional[nn.Module | list[nn.Module]] = None,
    val_min_mask_ratio: Optional[float] = None,
    val_max_mask_ratio: Optional[float] = None,
    val_cpm_c_mask_max: Optional[int] = None,
    val_cpm_p_mask_max: Optional[float] = None,
    val_cpm_pred_c_mask_max: Optional[int] = None,
    val_cpm_pred_p_mask_max: Optional[float] = None,
    val_cpm_pred_p_fixed: Optional[float] = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    log_on_step: bool = False,
  ):
    assert (module is not None) or (module_kwargs is not None), (
      "if module is not provided, module_kwargs is required"
    )
    assert num_warmup_steps <= num_training_steps, (
      f"num_warmup_steps ({num_warmup_steps}) should be <= num_training_steps "
      f"({num_training_steps})."
    )
    assert max_dim == 1, "TimesFMX is univariate; max_dim must be 1."
    super().__init__()
    if loss_func is None:
      loss_func = QuantileMTPLoss()
    self.save_hyperparameters(ignore=["module"])
    self.module = self.module_class(**module_kwargs) if module is None else module

    # The module is the single source of truth: the loss's objective and head
    # layout must agree with it.
    loss_func = self.hparams.loss_func
    if hasattr(loss_func, "shift") and loss_func.shift != self.module.predict_next:
      warnings.warn(
        f"loss_func.shift={loss_func.shift} disagrees with "
        f"module.predict_next={self.module.predict_next}; coercing loss shift "
        f"to match the model objective."
      )
      loss_func.shift = self.module.predict_next
    loss_func.predict_mean = self.module.predict_mean
    loss_func.quantile_levels = tuple(self.module.quantile_levels)

    # Validation metric: default to a median-head one-step NMAE aligned to the
    # module objective; a configured metric (or list) overrides it.
    if val_metric is None:
      self._val_metrics = [
        NMAEMetric(
          quantile_levels=self.module.quantile_levels,
          predict_mean=self.module.predict_mean,
          shift=self.module.predict_next,
        )
      ]
    else:
      self._val_metrics = val_metric if isinstance(val_metric, list) else [val_metric]

  # ------------------------------------------------------------------ forward
  def forward(self, **batch) -> tuple[torch.Tensor, ...]:
    return self.module(
      **{field: batch[field] for field in list(self.seq_fields) + ["sample_id"]}
    )

  def _loss_inputs(self, preds, target, loc, scale, batch):
    return dict(
      pred=preds,
      target=target,
      loc=loc,
      scale=scale,
      prediction_mask=batch["prediction_mask"],
      observed_mask=batch["observed_mask"],
      sample_id=batch["sample_id"],
    )

  def _batch_size(self, batch):
    return batch["sample_id"].max(dim=1).values.sum() if "sample_id" in batch else None

  def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
    preds, target, loc, scale = self(**batch)
    loss = self.hparams.loss_func(**self._loss_inputs(preds, target, loc, scale, batch))
    if not torch.isfinite(loss):
      # A non-finite loss here comes from a valid (unmasked) position -- e.g. a
      # bf16 overflow in the forward when a floored min_scale turns a near-constant
      # patch into a huge normalized spike. We can't skip the batch (returning None
      # is unsupported under DDP), so we let backward run and neutralize the bad
      # gradients in on_after_backward. Log a finite value so the epoch metric and
      # prog bar stay readable.
      warnings.warn(
        f"Non-finite train loss ({loss.item()}) at batch {batch_idx}; "
        "this step's gradients will be zeroed in on_after_backward."
      )
    self.log(
      f"train/{self.hparams.loss_func.__class__.__name__}",
      torch.nan_to_num(loss.detach()),
      on_step=self.hparams.log_on_step,
      on_epoch=True,
      prog_bar=True,
      logger=True,
      sync_dist=True,
      batch_size=self._batch_size(batch),
      rank_zero_only=True,
    )
    return loss

  def on_after_backward(self):
    # DDP-safe NaN guard (last line of defense). Gradients are already
    # all-reduced by the time this hook runs, so every rank sees identical
    # grads and makes the identical decision below (no desync). If ANY gradient
    # is non-finite, zero the whole step's gradients so the optimizer update
    # becomes a no-op instead of corrupting the weights. Norm-based gradient
    # clipping cannot rescue this (nan norm -> nan clip coeff -> nan grads).
    has_bad = False
    for p in self.parameters():
      if p.grad is not None and not torch.isfinite(p.grad).all():
        has_bad = True
        break
    if has_bad:
      warnings.warn(
        "Non-finite gradient detected; zeroing this step's gradients to "
        "protect the weights."
      )
      for p in self.parameters():
        if p.grad is not None:
          p.grad.zero_()

  def validation_step(
    self, batch: dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0
  ):
    preds, target, loc, scale = self(**batch)
    inputs = self._loss_inputs(preds, target, loc, scale, batch)
    val_loss = self.hparams.loss_func(**inputs)
    bs = self._batch_size(batch)
    self.log(
      f"val/{self.hparams.loss_func.__class__.__name__}",
      val_loss,
      on_step=self.hparams.log_on_step,
      on_epoch=True,
      prog_bar=True,
      logger=True,
      sync_dist=True,
      batch_size=bs,
      rank_zero_only=True,
    )
    for metric_func in self._val_metrics:
      metric = metric_func(**inputs)
      self.log(
        f"val/{metric_func.__class__.__name__}",
        metric,
        on_step=self.hparams.log_on_step,
        on_epoch=True,
        prog_bar=True,
        logger=True,
        sync_dist=True,
        batch_size=bs,
        rank_zero_only=True,
      )
    return val_loss

  # -------------------------------------------------------------- optimizer
  def configure_optimizers(self) -> dict:
    decay = set()
    no_decay = set()
    for pn, p in self.named_parameters():
      if not p.requires_grad:
        continue
      if pn.endswith("bias"):
        no_decay.add(pn)
      elif pn.endswith("per_dim_scale") or pn.endswith("phase_shifts"):
        no_decay.add(pn)
      elif pn.endswith("scale"):  # RMSNorm.scale
        no_decay.add(pn)
      elif pn.endswith("weight"):
        owner = self.get_submodule(pn.rsplit(".", 1)[0])
        if isinstance(owner, nn.Linear):
          decay.add(pn)
        else:  # nn.Embedding (mask_encoding), norms
          no_decay.add(pn)
      else:
        no_decay.add(pn)

    param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, (
      f"parameters {inter_params} made it into both decay/no_decay sets!"
    )
    assert len(param_dict.keys() - union_params) == 0, (
      f"parameters {param_dict.keys() - union_params} were not separated "
      f"into either decay/no_decay set!"
    )

    optim_groups = [
      {
        "params": [param_dict[pn] for pn in sorted(decay)],
        "weight_decay": self.hparams.weight_decay,
      },
      {
        "params": [param_dict[pn] for pn in sorted(no_decay)],
        "weight_decay": 0.0,
      },
    ]
    optimizer = torch.optim.AdamW(
      optim_groups,
      lr=self.hparams.lr,
      betas=(self.hparams.beta1, self.hparams.beta2),
      eps=1e-6,
    )
    scheduler = get_scheduler(
      SchedulerType.COSINE_WITH_RESTARTS,
      optimizer,
      num_warmup_steps=self.hparams.num_warmup_steps,
      num_training_steps=self.hparams.num_training_steps,
    )
    return {
      "optimizer": optimizer,
      "lr_scheduler": {
        "scheduler": scheduler,
        "monitor": "train_loss",
        "interval": "step",
      },
    }

  # --------------------------------------------------------------- transforms
  def _build_transform(
    self,
    min_mask_ratio: float,
    max_mask_ratio: float,
    c_pred_mask_max: float,
    p_pred_mask_max: float,
    c_mask_max: float,
    p_mask_max: float,
    p_pred_fixed: Optional[float] = None,
  ) -> Transformation:
    """Patch / mask / pack pipeline (univariate). Identical to MoiraiXPretrain
    except max_dim=1 and non-randomized variate ids (TimesFM has no variate
    embedding; the field is only carried)."""
    return (
      SampleDimension(
        max_dim=self.hparams.max_dim,
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
      )
      + GetPatchSize(
        min_time_patches=self.hparams.min_patches,
        target_field="target",
        patch_sizes=self.module.patch_size,
        patch_size_constraints=DefaultPatchSizeConstraints(),
        offset=True,
      )
      + PatchCrop(
        min_time_patches=self.hparams.min_patches,
        max_patches=self.module.max_seq_len,
        will_flatten=True,
        offset=True,
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
      )
      + PackFields(
        output_field="target",
        fields=("target",),
        feat=False,
      )
      + (
        ZScoreSampleFilter(
          prefix_ratio=self.hparams.zscore_filter_prefix_ratio,
          z_threshold=self.hparams.zscore_filter_threshold,
          max_frac_exceed=self.hparams.zscore_filter_max_frac_exceed,
        )
        if self.hparams.zscore_filter_prefix_ratio is not None
        else Identity()
      )
      + PackFields(
        output_field="past_feat_dynamic_real",
        fields=tuple(),
        optional_fields=("past_feat_dynamic_real",),
        feat=False,
      )
      + AddObservedMask(
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        observed_mask_field="observed_mask",
        collection_type=dict,
      )
      + ImputeTimeSeries(
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        imputation_method=CausalMeanImputation(),
      )
      + Patchify(
        max_patch_size=self.module.patch_size,
        fields=("target", "observed_mask"),
        optional_fields=("past_feat_dynamic_real",),
      )
      + AddVariateIndex(
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        variate_id_field="variate_id",
        expected_ndim=3,
        max_dim=self.hparams.max_dim,
        randomize=False,
        collection_type=dict,
      )
      + AddTimeIndex(
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        time_id_field="time_id",
        expected_ndim=3,
        collection_type=dict,
      )
      + MaskedPrediction(
        min_mask_ratio=min_mask_ratio,
        max_mask_ratio=max_mask_ratio,
        target_field="target",
        truncate_fields=("variate_id", "time_id", "observed_mask"),
        optional_truncate_fields=("past_feat_dynamic_real",),
        prediction_mask_field="prediction_mask",
        expected_ndim=3,
      )
      + ContiguousPatchPrediction(
        c_mask_max=c_pred_mask_max,
        p_mask_max=p_pred_mask_max,
        p_fixed=p_pred_fixed,
      )
      + ContiguousPatchMasking(
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        c_mask_max=c_mask_max,
        p_mask_max=p_mask_max,
      )
      + ExtendMask(
        fields=tuple(),
        optional_fields=("past_feat_dynamic_real",),
        mask_field="prediction_mask",
        expected_ndim=3,
      )
      + FlatPackCollection(field="variate_id", feat=False)
      + FlatPackCollection(field="time_id", feat=False)
      + FlatPackCollection(field="prediction_mask", feat=False)
      + FlatPackCollection(field="observed_mask", feat=True)
      + FlatPackFields(
        output_field="target",
        fields=("target",),
        optional_fields=("past_feat_dynamic_real",),
        feat=True,
      )
      + SelectFields(fields=list(self.seq_fields))
    )

  @property
  def train_transform_map(self) -> dict[str, Callable[..., Transformation]]:
    def default_train_transform():
      return self._build_transform(
        self.hparams.min_mask_ratio,
        self.hparams.max_mask_ratio,
        self.hparams.cpm_pred_c_mask_max,
        self.hparams.cpm_pred_p_mask_max,
        self.hparams.cpm_c_mask_max,
        self.hparams.cpm_p_mask_max,
        p_pred_fixed=self.hparams.cpm_pred_p_fixed,
      )

    return defaultdict(lambda: default_train_transform)

  @property
  def val_transform_map(self) -> dict[str, Callable[..., Transformation]]:
    h = self.hparams

    def _o(val, default):
      return val if val is not None else default

    def default_val_transform():
      return self._build_transform(
        min_mask_ratio=_o(h.val_min_mask_ratio, h.min_mask_ratio),
        max_mask_ratio=_o(h.val_max_mask_ratio, h.max_mask_ratio),
        c_pred_mask_max=_o(h.val_cpm_pred_c_mask_max, h.cpm_pred_c_mask_max),
        p_pred_mask_max=_o(h.val_cpm_pred_p_mask_max, h.cpm_pred_p_mask_max),
        c_mask_max=_o(h.val_cpm_c_mask_max, h.cpm_c_mask_max),
        p_mask_max=_o(h.val_cpm_p_mask_max, h.cpm_p_mask_max),
        p_pred_fixed=_o(h.val_cpm_pred_p_fixed, h.cpm_pred_p_fixed),
      )

    return defaultdict(lambda: default_val_transform)
