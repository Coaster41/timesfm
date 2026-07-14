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

"""TimesFMX pretraining entry point.

Copy of uni2ts cli/train.py: same DataModule / trainer / instantiate logic,
which works unchanged because TimesFMXPretrain fulfills the same contract
(seq_fields, pad_func_map, train_transform_map, val_transform_map). The only
additions are importing timesfm.pretrain (so Hydra can instantiate
TimesFMXPretrain) and deriving the Optuna metric name from the configured loss.
"""

import os
from functools import partial
from typing import Callable, Optional

import hydra
import lightning as L
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils._pytree import tree_map
from torch.utils.data import Dataset, DistributedSampler

import timesfm.pretrain  # noqa: F401  register TimesFMXPretrain for Hydra
from timesfm.pretrain.data import ResilientDataset
from uni2ts.common import hydra_util  # noqa: F401  hydra resolvers
from uni2ts.data.loader import DataLoader


class DataModule(L.LightningDataModule):
  def __init__(
    self,
    cfg: DictConfig,
    train_dataset: Dataset,
    val_dataset: Optional[Dataset | list[Dataset]],
  ):
    super().__init__()
    self.cfg = cfg
    self.train_dataset = train_dataset

    if val_dataset is not None:
      self.val_dataset = val_dataset
      self.val_dataloader = self._val_dataloader

  @staticmethod
  def get_dataloader(
    dataset: Dataset,
    dataloader_func: Callable[..., DataLoader],
    shuffle: bool,
    world_size: int,
    batch_size: int,
    num_batches_per_epoch: Optional[int] = None,
  ) -> DataLoader:
    sampler = (
      DistributedSampler(
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=shuffle,
        seed=0,
        drop_last=False,
      )
      if world_size > 1
      else None
    )
    return dataloader_func(
      dataset=dataset,
      shuffle=shuffle if sampler is None else None,
      sampler=sampler,
      batch_size=batch_size,
      num_batches_per_epoch=num_batches_per_epoch,
    )

  def train_dataloader(self) -> DataLoader:
    return self.get_dataloader(
      self.train_dataset,
      instantiate(self.cfg.train_dataloader, _partial_=True),
      self.cfg.train_dataloader.shuffle,
      self.trainer.world_size,
      self.train_batch_size,
      num_batches_per_epoch=self.train_num_batches_per_epoch,
    )

  def _val_dataloader(self) -> DataLoader | list[DataLoader]:
    return tree_map(
      partial(
        self.get_dataloader,
        dataloader_func=instantiate(self.cfg.val_dataloader, _partial_=True),
        shuffle=self.cfg.val_dataloader.shuffle,
        world_size=self.trainer.world_size,
        batch_size=self.val_batch_size,
        num_batches_per_epoch=None,
      ),
      self.val_dataset,
    )

  @property
  def train_batch_size(self) -> int:
    return self.cfg.train_dataloader.batch_size // (
      self.trainer.world_size * self.trainer.accumulate_grad_batches
    )

  @property
  def val_batch_size(self) -> int:
    return self.cfg.val_dataloader.batch_size // (
      self.trainer.world_size * self.trainer.accumulate_grad_batches
    )

  @property
  def train_num_batches_per_epoch(self) -> Optional[int]:
    if self.cfg.train_dataloader.num_batches_per_epoch is not None:
      return (
        self.cfg.train_dataloader.num_batches_per_epoch
        * self.trainer.accumulate_grad_batches
      )
    return None


@hydra.main(version_base="1.3", config_name="default.yaml")
def main(cfg: DictConfig):
  from hydra.core.hydra_config import HydraConfig

  try:
    output_dir = HydraConfig.get().runtime.output_dir
  except ValueError:
    output_dir = os.getcwd()

  if cfg.tf32:
    assert cfg.trainer.precision in [32, "bf16-mixed"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

  model: L.LightningModule = instantiate(cfg.model, _convert_="all")

  # Warm start weights from an HF checkpoint while keeping optimizer/LR schedule
  # fresh (unlike ckpt_path, which restores epoch/step state and would resume an
  # already-annealed schedule). Used for the Track A synthetic fine-tune probe.
  if cfg.get("warm_start_hf"):
    from timesfm.pretrain import TimesFMXModule

    pretrained = TimesFMXModule.from_pretrained(cfg.warm_start_hf)
    model.module.load_state_dict(pretrained.state_dict())
    del pretrained
    print(f"Warm-started module weights from {cfg.warm_start_hf}")

  if "collate_fn" not in cfg.train_dataloader:
    model.seq_fields = model.seq_fields + ("sample_id",)

  if cfg.compile:
    model.module.compile(mode=cfg.compile)
  trainer: L.Trainer = instantiate(cfg.trainer)

  # The '=' in the checkpoint name prevents direct loading with Hydra.
  trainer.callbacks[-1].CHECKPOINT_EQUALS_CHAR = "_"
  trainer.callbacks[-2].CHECKPOINT_EQUALS_CHAR = "_"

  # Univariate training draws some series too short to crop; ResilientDataset
  # resamples across dataset boundaries instead of hard-failing the worker.
  train_dataset: Dataset = ResilientDataset(
    instantiate(cfg.data).load_dataset(model.train_transform_map)
  )
  val_dataset: Optional[Dataset | list[Dataset]] = (
    tree_map(
      lambda ds: ResilientDataset(ds.load_dataset(model.val_transform_map)),
      instantiate(cfg.val_data, _convert_="all"),
    )
    if "val_data" in cfg
    else None
  )

  logger_version = trainer.logger.version
  if isinstance(logger_version, str):
    logger_version = hash(logger_version) % 10000
  L.seed_everything(cfg.seed + logger_version, workers=True)

  trainer.fit(
    model,
    datamodule=DataModule(cfg, train_dataset, val_dataset),
    ckpt_path=cfg.ckpt_path,
  )

  loss_clsname = cfg.model.loss_func["_target_"].split(".")[-1]
  metric_name = f"val/{loss_clsname}_epoch"
  best_val = trainer.callback_metrics.get(metric_name)
  if trainer.is_global_zero and best_val is not None:
    metric_path = os.path.join(output_dir, "best_val_metric.txt")
    with open(metric_path, "w") as f:
      f.write(str(float(best_val)))

  return float(best_val) if best_val is not None else float("inf")


if __name__ == "__main__":
  main()
