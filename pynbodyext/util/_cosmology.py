"""Read and validate the flat-universe parameters of a snapshot or mapping."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.util.arrays import scalar_in_units as _scalar


def _background(cosmology: Any) -> tuple[float, float]:
    p = cosmology.properties if isinstance(cosmology, SimSnap) else cosmology
    keys = ("h", "omegaM0", "omegaL0")
    if not isinstance(p, Mapping) or any(k not in p for k in keys):
        raise ValueError("Provide h, omegaM0 and omegaL0 in a snapshot or mapping.")
    h, m, v = (_scalar(p[k], "1", k) for k in keys)
    if h <= 0 or min(m, v) < 0 or m > 1 or not np.isclose(m + v, 1.0, atol=1e-8, rtol=0):
        raise ValueError("Require positive h and a flat matter and cosmological constant background.")
    return h, m
