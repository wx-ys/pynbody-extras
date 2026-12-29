"""Eliminate fixed and tied coordinates before numerical optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._model import by_band
from ._units import dimension

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from ._data import Band
    from ._model import Component, Guess
    from ._profiles import Limits
    from ._units import Calibration


def sky_terms(sky: bool | str, bands: list[Band]) -> dict[str, Limits]:
    if not isinstance(sky, bool) and sky not in ("constant", "plane"):
        raise ValueError("Use sky=False, True, 'constant' or 'plane'.")
    terms: dict[str, Limits] = {}
    if sky:
        for band in bands:
            poisson = band.objective == "poisson"
            level = float(np.median(band.data - band.background[band.valid]))
            if poisson and sky == "plane":
                raise ValueError("Poisson sky must be constant and nonnegative.")
            terms[by_band("sky.level", band.name)] = (
                max(level, 0.1) if poisson else level,
                0.0 if poisson else -np.inf,
                np.inf,
            )
            if sky == "plane":
                for key in ("sky.dx", "sky.dy"):
                    terms[by_band(key, band.name)] = (0.0, -np.inf, np.inf)
    return terms


def _roots(
    names: dict[str, Limits], parts: list[Component], shared: bool, ties: Mapping[str, str] | None
) -> dict[str, str]:
    links = dict(ties or {})
    if not isinstance(shared, bool):
        raise ValueError("shared_center must be boolean.")
    for source, target in links.items():
        if source not in names or target not in names:
            raise ValueError(f"Unknown parameter in tie {source} -> {target}.")
        if dimension(source) != dimension(target):
            raise ValueError("Tie only parameters of compatible dimensions in the same band.")

    def root(key: str) -> str:
        seen: set[str] = set()
        while key in links:
            if key in seen:
                raise ValueError("Cyclic parameter ties.")
            seen.add(key)
            key = links[key]
        return key

    if shared:
        for part in parts[1:]:
            for k in ("x0", "y0"):
                source, target = root(f"{part.name}.{k}"), root(f"{parts[0].name}.{k}")
                if source != target:
                    links[source] = target
    return {name: root(name) for name in names}


def _limits(
    specs: dict[str, Limits],
    roots: dict[str, str],
    convert: Calibration,
    fixed: Mapping[str, Any] | None,
    bounds: Mapping[str, tuple[Any, Any]] | None,
) -> tuple[dict[str, Limits], dict[str, float]]:
    pinned: dict[str, float] = {}
    for name, val in (fixed or {}).items():
        if name not in roots:
            raise ValueError(f"Unknown fixed parameter {name}.")
        key = roots[name]
        value = convert(val, name)
        if pinned.setdefault(key, value) != value:
            raise ValueError("Conflicting fixed values for tied parameters.")
    if bounds and set(bounds) - roots.keys():
        raise ValueError(f"Unknown bounds for {sorted(set(bounds) - roots.keys())}.")
    reduced: dict[str, Limits] = {}
    for name, key in roots.items():
        value, lo, hi = reduced.get(key, specs[key])
        lo, hi = max(lo, specs[name][1]), min(hi, specs[name][2])
        if bounds and name in bounds:
            a, b = bounds[name]
            if a is not None:
                lo = max(lo, convert(a, name))
            if b is not None:
                hi = min(hi, convert(b, name))
        if not lo < hi:
            raise ValueError(f"Empty bounds for {key}. Use fixed for an exact value.")
        if key in pinned and not lo <= pinned[key] <= hi:
            raise ValueError(f"Fixed {key} violates bounds.")
        reduced[key] = float(np.clip(value, lo, hi)), lo, hi
    return reduced, pinned


def _scale(name: str, initial: float, guess: Guess, bands: list[Band]) -> float:
    key, _, band = name.partition("@")
    if key.startswith("sky."):
        data = next(b.data for b in bands if b.name == band)
        brightness = float(np.max(abs(data))) or 1.0
        return brightness if key == "sky.level" else brightness / guess.size
    field = key.split(".")[1]
    if field == "flux":
        return max(initial, guess.flux[band] / 10)
    if field in ("x0", "y0"):
        return guess.size * 0.25
    if field == "pa":
        return 40.0
    if field == "q":
        return 0.35
    return abs(initial) or 1.0


@dataclass(frozen=True)
class Parameters:
    """Independent coordinate vector, normalized by characteristic physical scales."""

    names: tuple[str, ...]
    roots: dict[str, str]
    fixed: dict[str, float]
    start: np.ndarray
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray
    origin: np.ndarray
    linear: np.ndarray
    full_turn: frozenset[str]

    @classmethod
    def create(
        cls,
        parts: list[Component],
        specs: dict[str, Limits],
        bands: list[Band],
        guess: Guess,
        shared: bool,
        ties: Mapping[str, str] | None,
        fixed: Mapping[str, Any] | None,
        bounds: Mapping[str, tuple[Any, Any]] | None,
        convert: Calibration,
    ) -> Parameters:
        roots = _roots(specs, parts, shared, ties)
        reduced, pinned = _limits(specs, roots, convert, fixed, bounds)
        names = tuple(k for k in reduced if k not in pinned)
        v, lo, hi = np.array([reduced[k] for k in names], dtype=float).reshape(-1, 3).T
        scale = np.array([_scale(k, x, guess, bands) for k, x in zip(names, v, strict=True)])
        linear = np.array([k.startswith("sky.") or k.partition("@")[0].endswith(".flux") for k in names], dtype=bool)
        # Solver tolerances and difference steps must follow the size of a
        # source, independent of an arbitrary translation of the detector.
        x, y = bands[0].grid.centres
        midpoint = {"x0": (x[0] + x[-1]) / 2, "y0": (y[0] + y[-1]) / 2}
        origin = np.array([midpoint.get(k.partition(".")[2], 0.0) for k in names])
        return cls(
            names,
            roots,
            pinned,
            (v - origin) / scale,
            (lo - origin) / scale,
            (hi - origin) / scale,
            scale,
            origin,
            linear,
            frozenset(roots[f"{part.name}.pa"] for part in parts if any(m % 2 and amp for m, amp, _ in part.modes)),
        )

    def expand(self, x: np.ndarray) -> dict[str, float]:
        values = self.fixed | dict(zip(self.names, map(float, x * self.scale + self.origin), strict=True))
        return {k: values[key] for k, key in self.roots.items()}

    def jitter(self, rng: np.random.Generator) -> np.ndarray:
        offset = rng.normal(0, 0.6, self.start.shape)
        x = self.start + offset
        positive = self.low >= 0
        x[positive] = self.start[positive] * np.exp(offset[positive])
        for i, name in enumerate(self.names):
            if name.endswith(".pa"):
                span = 180 if name in self.full_turn else 90
                x[i] = self.start[i] + rng.uniform(-span, span) / self.scale[i]
        return np.clip(x, self.low, self.high)
