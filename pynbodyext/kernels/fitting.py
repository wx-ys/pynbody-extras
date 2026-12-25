"""Least-squares fits on measured arrays."""

import numpy as np


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit an unweighted line to finite pairs, centering before forming products."""
    if len(x) < 2:
        return np.nan, np.nan
    dx = x - x.mean()
    ss = dx @ dx
    if ss <= 0:
        return np.nan, np.nan
    slope = float((dx @ (y - y.mean())) / ss)
    return slope, float(y.mean() - slope * x.mean())
