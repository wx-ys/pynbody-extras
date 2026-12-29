"""Compile named photometric components into shared geometry and per-band fluxes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util._integers import as_integer

if TYPE_CHECKING:
    from ._grid import Grid
    from ._units import Calibration
from ._profiles import Limits, Modes, Profile, definitions, density, law

Model = str | Mapping[str, Mapping[str, Any]]
_PRESETS = {"bulge": "sersic", "disk": "exponential", "bar": "ferrers"}


def number(value: Any, name: str) -> float:
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "fiu" or np.ma.is_masked(value) or units.has_unit(value) or not np.isfinite(a):
        raise ValueError(f"{name} must be a finite number in the indicated units.")
    return float(a)


def by_band(name: str, band: str) -> str:
    return f"{name}@{band}" if band else name


def in_band(value: Any, band: str, bands: tuple[str, ...]) -> Any:
    if not isinstance(value, Mapping):
        return value
    if set(value) != set(bands):
        raise ValueError(f"Specify one value for each band {bands}.")
    return value[band]


def _modes(spec: Any) -> Modes:
    modes = tuple((as_integer(m, "harmonic"), number(a, "amplitude"), number(p, "phase")) for m, a, p in spec)
    if any(m > 64 for m, _, _ in modes) or sum(abs(a) for _, a, _ in modes) >= 0.95:
        raise ValueError("Use Fourier orders 1 to 64 and sum of absolute amplitudes below 0.95.")
    return modes


@dataclass(frozen=True)
class Component:
    name: str
    profile: str
    role: str
    shape: tuple[str, ...]
    modes: Modes
    custom: Profile | None

    def template(self, grid: Grid, pars: dict[str, float]) -> np.ndarray:
        x0, y0 = pars["x0"], pars["y0"]
        if self.profile == "point":
            return grid.sample(None, self.profile, pars, self.modes)
        if self.profile == "gaussian" and "boxiness" not in pars and not self.modes:
            return grid.gaussian(x0, y0, pars["sigma"], pars["q"], pars["pa"])
        source = law(self.profile, {k: pars[k] for k in self.shape}, self.custom)
        evaluate = density(source.radial, source.moment, pars["q"], pars["pa"], pars.get("boxiness", 0), self.modes)
        return grid.sample(evaluate, self.profile, pars, self.modes, source)


@dataclass(frozen=True)
class Guess:
    x0: float
    y0: float
    q: float
    pa: float
    size: float
    flux: dict[str, float]


def _specifications(model: Model) -> Mapping[str, Mapping[str, Any]]:
    if isinstance(model, str):
        if model in ("bulge+disk", "bulge+disk+bar", "disk"):
            return {name: {"profile": _PRESETS[name]} for name in model.split("+")}
        return {model: {"profile": model}}
    if not isinstance(model, Mapping) or not model:
        raise ValueError("Provide a nonempty mapping of named components or a preset.")
    for name, spec in model.items():
        if not isinstance(name, str) or not name.isidentifier() or name == "sky":
            raise ValueError("A component name must be an identifier other than sky.")
        if not isinstance(spec, Mapping):
            raise ValueError("Each named component needs a mapping with a profile.")
    return model


def _fluxes(name: str, flux: Any, totals: dict[str, float], count: int, convert: Calibration) -> dict[str, Limits]:
    result: dict[str, Limits] = {}
    for band, total in totals.items():
        path = by_band(f"{name}.flux", band)
        initial = total / count if flux is None else convert(in_band(flux, band, tuple(totals)), path)
        if initial < 0:
            raise ValueError("Component flux must be nonnegative.")
        result[path] = initial, 0.0, np.inf
    return result


def components(
    model: Model, grid: Grid, convert: Calibration, profiles: Mapping[str, Profile] | None, guess: Guess | None = None
) -> tuple[list[Component], dict[str, Limits]]:
    x, y = grid.centres
    dx, dy = grid.widths
    scale = min(np.ptp(x) + dx.mean(), np.ptp(y) + dy.mean())
    pixel = min(dx.min(), dy.min())
    fitting = guess is not None
    if guess is None:
        guess = Guess((x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2, 1, 0, scale / 5, {"": 1.0})
    builtins = definitions(guess.size, pixel * 0.02 if fitting else 1e-12 * pixel, scale * 10 if fitting else np.inf)
    if profiles and set(profiles).intersection(builtins):
        raise ValueError("Custom profile names must be distinct from the built-in names.")
    model = _specifications(model)
    result: list[Component] = []
    limits: dict[str, Limits] = {}
    for name in sorted(model):
        settings = dict(model[name])
        profile = settings.pop("profile", None)
        if not isinstance(profile, str):
            raise ValueError(f"{name} needs a profile name.")
        role = settings.pop("role", name if name in _PRESETS else "other")
        if role not in ("bulge", "disk", "bar", "other"):
            raise ValueError("Component role must be bulge, disk, bar or other.")
        custom = (profiles or {}).get(profile)
        if profile not in builtins and not isinstance(custom, Profile):
            raise ValueError(f"Unknown profile {profile!r}.")
        shape = dict(custom.parameters if custom is not None else builtins[profile])
        if any(
            not k.isidentifier() or k in ("x0", "y0", "pa", "q", "boxiness", "flux", "profile", "role", "fourier")
            for k in shape
        ):
            raise ValueError("Invalid or reserved radial parameter.")
        if role == "bulge" and len(model) > 1 and "re" in shape and custom is None:
            a, lo, hi = shape["re"]
            shape["re"] = max(lo, a * 0.3), lo, hi
        limits_local: dict[str, Limits] = {"x0": (guess.x0, -np.inf, np.inf), "y0": (guess.y0, -np.inf, np.inf)}
        modes: Modes = ()
        if profile != "point":
            limits_local["q"] = (0.4 if role == "bar" and fitting else guess.q, 0.01, 1.0)
            limits_local["pa"] = (guess.pa, -np.inf, np.inf)
            if "boxiness" in settings:
                limits_local["boxiness"] = (0, -1, 6)
            modes = _modes(settings.pop("fourier", ()))
        limits_local.update(shape)
        for key, (initial, low, high) in limits_local.items():
            path = f"{name}.{key}"
            value = convert(settings.pop(key, initial), path)
            if not low < high or not low <= value <= high:
                raise ValueError(f"{path} must lie in [{low}, {high}].")
            limits[path] = value, low, high
        flux = settings.pop("flux", None)
        if settings:
            raise ValueError(f"Unknown parameters for {name}: {sorted(settings)}.")
        limits.update(_fluxes(name, flux, guess.flux, len(model) if fitting else 1, convert))
        result.append(Component(name, profile, role, tuple(shape), modes, custom))
    return result, limits


def geometry(part: Component, params: dict[str, float]) -> dict[str, float]:
    prefix = part.name + "."
    return {
        k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix) and k.split("@")[0] != prefix + "flux"
    }
