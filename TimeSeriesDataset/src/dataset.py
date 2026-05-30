"""Time-series sliding-window Dataset."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class TimeSeriesWindowDataset(Dataset):
    """Sliding-window dataset over a single long multivariate series.

    Input window: `seq_len` past steps
    Target window: `pred_len` future steps
    """

    def __init__(
        self,
        data: np.ndarray,
        seq_len: int,
        pred_len: int,
        stride: int = 1,
    ):
        assert data.ndim == 2, "expect [T, C]"
        self.data = torch.from_numpy(data.astype(np.float32))
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.stride = stride
        # number of valid windows
        last_start = data.shape[0] - seq_len - pred_len
        if last_start < 0:
            raise ValueError("series too short for the requested windows")
        self.starts = np.arange(0, last_start + 1, stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        x = self.data[s : s + self.seq_len]
        y = self.data[s + self.seq_len : s + self.seq_len + self.pred_len]
        return x, y


def load_train_array(csv_path: str | Path) -> np.ndarray:
    df = pd.read_csv(csv_path)
    return df.values.astype(np.float32)


def make_splits(
    data: np.ndarray,
    seq_len: int,
    pred_len: int,
    val_ratio: float = 0.1,
    stride: int = 1,
):
    """Time-ordered split: last `val_ratio` of time used as validation.

    We add a small overlap so that the val windows still have full context.
    """
    T = data.shape[0]
    val_len = int(T * val_ratio)
    train_end = T - val_len
    val_start = max(0, train_end - seq_len)  # ensure first val window has full history

    train_data = data[:train_end]
    val_data = data[val_start:]

    train_ds = TimeSeriesWindowDataset(train_data, seq_len, pred_len, stride=stride)
    val_ds = TimeSeriesWindowDataset(val_data, seq_len, pred_len, stride=1)
    return train_ds, val_ds
