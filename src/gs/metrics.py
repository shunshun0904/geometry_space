"""評価指標。コンペの評価は RMSLE（自然対数、予測値・正解値とも 0 以上）。"""

from __future__ import annotations

import numpy as np


def rmsle(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmse_log1p(log_true, log_pred) -> float:
    """log1p 済みの値どうしの RMSE（= 元の値での RMSLE）。"""
    d = np.asarray(log_pred, dtype=np.float64) - np.asarray(log_true, dtype=np.float64)
    return float(np.sqrt(np.mean(d**2)))
