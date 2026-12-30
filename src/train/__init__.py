"""Training: UA-MetaFusion loss (MNRL + RCMA, batch norm)."""

from src.train.trainer import (
    UAMACADataset,
    set_seed,
    train_supervised_no_teacher,
    train_ua_maca,
)

__all__ = [
    "UAMACADataset",
    "set_seed",
    "train_supervised_no_teacher",
    "train_ua_maca",
]
