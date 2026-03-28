"""Small helper utilities used throughout the tutorial."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random state for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - device specific
        torch.cuda.manual_seed_all(seed)


class TargetScaler:
    """Standardize regression targets and invert the transform when needed."""

    def __init__(self) -> None:
        self.mean: float = 0.0
        self.std: float = 1.0
        self._fitted: bool = False

    def fit(self, values: Iterable[float]) -> "TargetScaler":
        arr = np.asarray(list(values), dtype=np.float32)
        if arr.size == 0:
            raise ValueError("Cannot fit scaler without data")
        self.mean = float(arr.mean())
        std = float(arr.std())
        self.std = std if std > 1e-8 else 1.0
        self._fitted = True
        return self

    def transform_value(self, value: float) -> float:
        self._check_fitted()
        return (value - self.mean) / self.std

    def inverse_transform_value(self, value: float) -> float:
        self._check_fitted()
        return value * self.std + self.mean

    def inverse_transform_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        self._check_fitted()
        return tensor * self.std + self.mean

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("TargetScaler must be fitted before use")


def plot_pred_vs_true(y_true, y_pred, path: str | Path) -> None:
    """Create a simple scatter plot comparing predictions and targets."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(4, 4))
    plt.scatter(y_true, y_pred, alpha=0.7)
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
    plt.xlabel("True value")
    plt.ylabel("Predicted value")
    plt.title("Predicted vs. True")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
