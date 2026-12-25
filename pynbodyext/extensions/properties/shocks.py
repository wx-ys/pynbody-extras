"""Simulator shock diagnostics and independent checks of ideal gas jumps."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._dynamics import _total
from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.extensions._shared.directional import _cell_groups
from pynbodyext.extensions._shared.magnetism import _vector
from pynbodyext.extensions._shared.neighbourhood import _physical
from pynbodyext.util._particle_fields import _ratio, check_field_names as _check_names, gas_scalar, gas_volume
from pynbodyext.util.arrays import scalar_in_units as _scalar

__all__ = ["ShockDiagnostics", "DirectionalShocks", "shock_jumps"]

_DISSIPATION = {"specific": "erg g^-1 s^-1", "volume": "erg cm^-3 s^-1", "power": "erg s^-1"}
_SPEED = "km s^-1"
_STATE = {"rho": "g cm^-3", "temp": "K", "pressure": "erg cm^-3", "vel": _SPEED}


def _normal(vector: np.ndarray) -> np.ndarray:
    length = np.hypot.reduce(vector, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Provide a finite nonzero normal at every sampled boundary.")
    return vector / length[..., None]


def _dissipation(sim: SimSnap, field: str, basis: str) -> np.ndarray:
    with sim.lazy_derive_off:
        if not units.has_unit(sim[field]) or sim[field].units.is_dimensionless():
            raise ValueError("Dissipation requires units including physical time.")
    rate = gas_scalar(sim, field, _DISSIPATION[basis])
    if basis == "volume":
        return rate * gas_volume(sim)
    if basis == "specific":
        return rate * gas_scalar(sim, "mass", "g")
    return rate


@PropertyBase.dataclass
class ShockDiagnostics(PropertyBase[dict[str, Any]]):
    """Summarize supplied shock flags and resolved dissipation on selected gas.

    Parameters
    ----------
    flag_field : str
        Simulator shock indicator.
    frame : str, keyword-only
        Shared velocity frame label. No shift is applied.
    mach_field : str, keyword-only, optional
        Shock Mach number per flagged element.
    normal_field : str, keyword-only, optional
        Signed front normals with three components.
    dissipation_field : str, keyword-only, optional
        Unit-bearing energy loss field.
    dissipation_basis : str, keyword-only, optional
        Power normalization, required with dissipation_field.

    Returns
    -------
    dict
        ``.run(sim).value`` contains the flagged mask, flagged_count and any supplied
        diagnostics in selection order.

    See Also
    --------
    shock_jumps : Test jump conditions on matched states.

    Notes
    -----
    A positive flag marks a gas element. flagged_count is an element count.
    The Mach field must represent shock strength in the simulator's convention.
    frame records the supplied reference frame without transforming data.
    Normal directions retain their original sign and are normalized to unity.
    Missing information on unflagged elements is ignored.

    With a dissipation_field, declare dissipation_basis as "specific" for
    power per unit gas mass, "volume" for power per unit volume, or "power"
    for power per element. Rates must be unit bearing and nonnegative on
    flagged elements. The result sums only their power, in erg/s. An unknown
    normalization or time unit should be left unspecified to omit the budget.

    Examples
    --------
    Use gas with two positive entries in its shock flag field.

    >>> from pynbodyext.properties import ShockDiagnostics
    >>> out = ShockDiagnostics("shock", frame="box")(gas)
    >>> assert out["flagged_count"] == 2
    """

    signature_name = "pynbodyext.properties.ShockDiagnostics"
    flag_field: str = Param.static()
    frame: str = Param.static(kw_only=True)
    mach_field: str | None = Param.static(default=None, kw_only=True)
    normal_field: str | None = Param.static(default=None, kw_only=True)
    dissipation_field: str | None = Param.static(default=None, kw_only=True)
    dissipation_basis: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.frame, self.flag_field)
        for key in (self.mach_field, self.normal_field, self.dissipation_field):
            if key is not None:
                _check_names(key)
        if self.dissipation_basis is not None and (
            self.dissipation_basis not in _DISSIPATION or self.dissipation_field is None
        ):
            raise ValueError("Specify a dissipation field with power, specific or volume basis.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Summarize the supplied shock flags and dissipation measurements for the selected gas."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before reading shock diagnostics.")
        with sim.lazy_derive_off:
            raw = sim[params.flag_field]
        if raw.shape != (len(sim),) or raw.dtype.kind not in "biuf" or not np.isfinite(raw).all():
            raise ValueError("Supply one finite flag per gas element.")
        if units.has_unit(raw):
            raw.units.ratio("1")
        flagged = np.asarray(raw) > 0
        selected = sim[flagged]
        result: dict[str, Any] = {
            "flagged": flagged,
            "flagged_count": int(flagged.sum()),
            "frame": params.frame,
            "dissipation_basis": params.dissipation_basis,
        }
        if params.mach_field is not None:
            mach = np.full(len(sim), np.nan)
            mach[flagged] = gas_scalar(selected, params.mach_field, "1")
            result["mach"] = SimArray(mach, "1")
        if params.normal_field is not None:
            normal = np.full((len(sim), 3), np.nan)
            normal[flagged] = _normal(_vector(selected, params.normal_field, "1"))
            result["normal"] = normal
        if params.dissipation_basis is not None:
            power = np.zeros(len(sim))
            power[flagged] = _dissipation(selected, params.dissipation_field, params.dissipation_basis)
            result["power"] = SimArray(power, "erg s^-1")
            result["total_power"] = SimArray(power.sum(), "erg s^-1")
        return result


def _values(value: Any, unit: str) -> np.ndarray:
    if np.ma.is_masked(value) or np.asarray(value).dtype.kind not in "iuf":
        raise ValueError(f"Supply unmasked real values in {unit}.")
    context = value.conversion_context() if hasattr(value, "conversion_context") else {}
    values = np.asarray(_physical(value, unit, **context), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Jump inputs must be finite.")
    return values


def _state(data: Mapping[str, Any]) -> dict[str, np.ndarray]:
    state = {key: _values(data[key], unit) for key, unit in _STATE.items()}
    shape = state["rho"].shape
    for key in ("rho", "temp", "pressure"):
        if state[key].shape != shape or np.any(state[key] <= 0):
            raise ValueError("Density, temperature and pressure must be positive and aligned.")
    if state["vel"].shape != (*shape, 3):
        raise ValueError("Provide one velocity vector per boundary.")
    return state


def _assumptions(frame: str, gamma: float, tolerance: float) -> tuple[float, float]:
    _check_names(frame)
    g = _scalar(gamma, "1", "gamma")
    t = _scalar(tolerance, "1", "tolerance")
    if g <= 1 or not 0 <= t < 1:
        raise ValueError("Require gamma > 1 and 0 <= tolerance < 1.")
    return g, t


def _jumps(
    up: Mapping[str, np.ndarray],
    down: Mapping[str, np.ndarray],
    n: np.ndarray,
    frame: str,
    gamma: float,
    tolerance: float,
) -> dict[str, Any]:
    density = down["rho"] / up["rho"]
    pressure = down["pressure"] / up["pressure"]
    temperature = down["temp"] / up["temp"]
    change = up["vel"] - down["vel"]
    drop = np.sum(change * n, axis=-1)
    tangent = np.linalg.norm(change - drop[..., None] * n, axis=-1)
    sound = np.sqrt(gamma * up["pressure"] / up["rho"]) / 1e5
    contact = (
        (np.abs(pressure - 1) <= tolerance)
        & (np.abs(drop) <= tolerance * sound)
        & (np.abs(density - 1) > tolerance)
        & ((density - 1) * (temperature - 1) < 0)
    )
    candidate = (drop > 0) & (pressure > 1) & (density > 1) & (temperature > 1)
    # Recover the upstream Mach number from the pressure jump, then
    # independently test density, temperature and all velocity components.
    m2 = np.where(candidate, 1 + (gamma + 1) / (2 * gamma) * (pressure - 1), np.nan)
    mach = np.sqrt(m2)
    compression = (gamma + 1) * m2 / ((gamma - 1) * m2 + 2)
    incoming = sound * mach
    expected_drop = incoming * (1 - 1 / compression)
    consistent = (
        candidate
        & (np.abs(density / compression - 1) <= tolerance)
        & (np.abs(temperature * compression / pressure - 1) <= tolerance)
        & (np.abs(drop - expected_drop) <= tolerance * expected_drop)
        & (tangent <= tolerance * expected_drop)
    )
    return {
        "frame": frame,
        "normal": n,
        "gamma": gamma,
        "tolerance": tolerance,
        "density_ratio": SimArray(density, "1"),
        "pressure_ratio": SimArray(pressure, "1"),
        "temperature_ratio": SimArray(temperature, "1"),
        "velocity_drop": SimArray(drop, _SPEED),
        "tangential_change": SimArray(tangent, _SPEED),
        "candidate": candidate,
        "contact": contact,
        "consistent": consistent,
        "mach": SimArray(mach, "1"),
        "shock_speed": SimArray(np.sum(up["vel"] * n, axis=-1) - incoming, _SPEED),
    }


def shock_jumps(
    upstream: Mapping[str, Any],
    downstream: Mapping[str, Any],
    normal: Any,
    *,
    frame: str,
    gamma: float = 5 / 3,
    tolerance: float = 0.1,
) -> dict[str, Any]:
    """Check matched upstream and downstream states for ideal gas jumps.

    Parameters
    ----------
    upstream : mapping
        Gas state before the jump.
    downstream : mapping
        Matched gas state after the jump.
    normal : array-like
        Nonzero vector from upstream to downstream, shared or per state.
    frame : str, keyword-only
        Shared velocity frame label. No shift is applied.
    gamma : float, keyword-only, default 1.6666666666666667
        Adiabatic index greater than one.
    tolerance : float, keyword-only, default 0.1
        Relative tolerance on the specified numerical checks.

    Returns
    -------
    dict
        Aligned candidate, contact and consistent masks, mach, velocity_drop and
        shock_speed in the supplied frame (km/s for speeds).

    See Also
    --------
    ShockDiagnostics : Read a simulator-provided shock catalogue.

    Notes
    -----
    Each mapping supplies aligned rho (g/cm³), temp (K), pressure (erg/cm³)
    and vel (km/s, trailing xyz) as arrays or scalars. A normal points from
    upstream to downstream. Give one direction or one per state. frame names
    the common velocity frame. Positive velocity_drop indicates convergence.

    candidate requires compression and increasing rho, temp and pressure.
    contact marks opposing temperature and density jumps at nearly continuous
    pressure and normal velocity (tolerance in units of upstream sound speed).
    A pressure-derived normal Mach estimate and signed shock_speed in frame
    are reported only for candidates. consistent additionally tests the
    ideal, adiabatic, fixed-composition jump ratios and velocity differences.
    tolerance applies to the predicted ratios and to velocity errors relative
    to the predicted normal drop. These checks do not identify distinct shocks.

    Examples
    --------
    An ideal stationary front at Mach three has a pressure ratio of eleven.

    >>> from pynbodyext.properties import shock_jumps
    >>> import numpy as np
    >>> a = dict(rho=1e-24, pressure=6e-15, temp=100, vel=[3, 0, 0])
    >>> b = dict(rho=3e-24, pressure=66e-15, temp=1100 / 3, vel=[1, 0, 0])
    >>> out = shock_jumps(a, b, [1, 0, 0], frame="box")
    >>> assert out["consistent"] and np.isclose(out["mach"], 3)
    """
    gamma, tolerance = _assumptions(frame, gamma, tolerance)
    a, b = _state(upstream), _state(downstream)
    n = _values(normal, "1")
    shape = a["vel"].shape
    if shape != b["vel"].shape or n.shape not in ((3,), shape):
        raise ValueError("Upstream, downstream and normals must align.")
    return _jumps(a, b, np.broadcast_to(_normal(n), shape).copy(), frame, gamma, tolerance)


def _pairs(sim: SimSnap, params: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    data = params.source
    axes = data["directions"]
    edges = np.asarray(data["radial_edges"])
    radii = np.asarray(data["candidate_radius"])
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    pos = sim["pos"]
    scale = pos.units.ratio("kpc", **sim.conversion_context())
    inside, group = _cell_groups(np.asarray(pos, dtype=float), axis, axes, scale)
    masses = gas_scalar(sim, "mass", "Msol")[inside]
    amount = np.asarray(data["mass"])
    if not np.array_equal(np.bincount(group, minlength=amount.size).reshape(amount.shape), data["count"]):
        raise ValueError("Directional candidate membership changed. Recompute in the same particle selection.")
    selected = np.isfinite(radii)
    index = np.flatnonzero(selected)
    outer = np.searchsorted(edges, radii[selected])

    def pair(field: np.ndarray) -> np.ndarray:
        sums = _total(group, masses * field[inside], amount.size).reshape(amount.shape)
        mean = _ratio(sums, amount)
        result = np.full((len(radii), 2), np.nan)
        result[selected, 0] = mean[outer - 1, index]
        result[selected, 1] = mean[outer, index]
        return result

    states = {
        key: pair(gas_scalar(sim, name, _STATE[key]))
        for key, name in (("rho", "rho"), ("pressure", params.pressure_field), ("temp", params.temperature_field))
    }
    states["vel"] = np.stack([pair(v) for v in _vector(sim, "vel", _SPEED).T], axis=-1)
    valid = selected.copy()
    for key in ("rho", "pressure", "temp"):
        valid &= np.all(states[key] > 0, axis=1)
    outward = states["rho"][:, 1] >= states["rho"][:, 0]
    normal = np.where(outward[:, None], axes, -axes)
    normal[~valid] = np.nan
    up = {}
    down = {}
    for key, value in states.items():
        value[~valid] = np.nan
        rows = np.arange(len(valid))
        up[key] = value[rows, (~outward).astype(int)]
        down[key] = value[rows, outward.astype(int)]
    return up, down, normal


@PropertyBase.dataclass
class DirectionalShocks(PropertyBase[dict[str, Any]]):
    """Review DirectionalCGM candidates on the same gas selection.

    Parameters
    ----------
    source : DirectionalCGM
        Unfiltered, untransformed boundary detector for this gas sample.
    frame : str, keyword-only
        Shared velocity frame label. No shift is applied.
    pressure_field : str, keyword-only, default p
        Thermal pressure field in physical units.
    temperature_field : str, keyword-only, default temp
        Gas temperature field convertible to K.
    gamma : float, keyword-only, default 1.6666666666666667
        Adiabatic index greater than one.
    tolerance : float, keyword-only, default 0.1
        Relative tolerance on the specified numerical checks.

    Returns
    -------
    dict
        ``.run(sim).value`` contains candidate_radius in kpc, valid and ideal-gas
        jump diagnostics per direction.

    See Also
    --------
    shock_jumps : Inspect already matched upstream and downstream states.

    Notes
    -----
    Compare mass-weighted means in the two angular cells bordering each
    voted radius. The assumed normal follows the supplied radial direction
    from lower to higher density. Positive density, thermal pressure and
    temperature are required on both sides. Missing pairs retain their
    angular row with valid=False, missing ratios and no classification.
    The tests in shock_jumps assume an ideal gas and a locally planar front.
    No new candidate radii are sought. Apply filters and transforms jointly.

    Examples
    --------
    Select uniform gas with physical rho, p, temp and vel at 1 kpc. A single populated
    shell yields no pair.

    >>> from pynbodyext.properties import DirectionalShocks
    >>> import numpy as np
    >>> from pynbodyext.properties import DirectionalCGM
    >>> source = DirectionalCGM([0, 2, 4], [[1, 0, 0]], [4 * np.pi])
    >>> out = DirectionalShocks(source, frame="box")(gas)
    >>> assert not out["valid"].any()
    """

    signature_name = "pynbodyext.properties.DirectionalShocks"
    source: Param[Any]
    frame: str = Param.static(kw_only=True)
    pressure_field: str = Param.static(default="p", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    gamma: float = Param.static(default=5 / 3, kw_only=True)
    tolerance: float = Param.static(default=0.1, kw_only=True)

    def __post_init__(self) -> None:
        _assumptions(self.frame, self.gamma, self.tolerance)
        _check_names(self.pressure_field, self.temperature_field)
        if (
            not is_measurement(self.source, "DirectionalCGM")
            or self.source.scope.transforms
            or self.source.scope.filter is not None
        ):
            raise ValueError(
                "Use a DirectionalCGM source and apply filters and transforms to the enclosing measurement."
            )

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Evaluate ideal-gas jump diagnostics across valid directional shock candidates."""
        gamma, tolerance = _assumptions(params.frame, params.gamma, params.tolerance)
        up, down, n = _pairs(sim, params)
        return {
            **_jumps(up, down, n, params.frame, gamma, tolerance),
            "candidate_radius": params.source["candidate_radius"].copy(),
            "directions": params.source["directions"].copy(),
            "valid": np.isfinite(n[:, 0]),
        }
