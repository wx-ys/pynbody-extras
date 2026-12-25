"""Rates for a finite stellar formation window."""

import numpy as np

from pynbodyext.util._stellar_inputs import _time


def _recent(now: float, birth: np.ndarray, formed: np.ndarray, window: float) -> np.ndarray:
    """Particle rates averaged over the last window in Gyr, including both endpoints."""
    width = _time(window, "window")
    # The uncertainty in now - width is set by the larger input, not by
    # the possibly tiny difference (e.g. 1 Gyr - 0.95 Gyr = 50 Myr).
    lower = max(0.0, (now - width) - np.spacing(now))
    return np.where(birth >= lower, formed / (width * 1e9), 0.0)
