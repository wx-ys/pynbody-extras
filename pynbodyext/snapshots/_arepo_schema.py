"""The cosmological AREPO conventions shared by lazy snapshots and bounded reads."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import split_cosmological_unit

_KPC_CM = 3.085678e21
_MSOL_G = 1.989e33
_KMS_CGS = 1e5
_IDS = {"ParticleIDs", "ParentID", "TracerID"}
FORMATION_FIELD = "GFM_StellarFormationTime"
_VECTORS = {"Coordinates", "CenterOfMass", "Velocities"}
_MASS = {"Masses", "HighResGasMass", "GFM_InitialMass"}
_DIMENSIONLESS = {
    *_IDS,
    FORMATION_FIELD,
    "ElectronAbundance",
    "NeutralHydrogenAbundance",
    "GFM_Metallicity",
    "GFM_Metals",
    "Machnumber",
}
_BUILTINS = _MASS | _DIMENSIONLESS | _VECTORS | {"Density", "InternalEnergy", "StarFormationRate"}


_GAS_SCALARS = {"HIMassFraction", "HIIMassFraction", "H2IMassFraction", "ElectronMassFraction", "Temperature"}


def _numbers(attrs: Any, key: str, *, vector: bool = False, integer: bool = False) -> np.ndarray:
    arr = np.asarray(attrs.get(key))
    if (
        arr.shape != ((6,) if vector else ())
        or arr.dtype.kind not in ("iu" if integer else "iuf")
        or not np.isfinite(arr).all()
        or np.any(arr < 0)
    ):
        raise ValueError(f"Missing or invalid AREPO header {key}.")
    return arr


@dataclass(frozen=True)
class Header:
    counts: tuple[int, ...]
    masses: tuple[float, ...]
    a: float
    h: float
    box: float
    length: float
    mass: float
    velocity: float


def read_header(f: Any, parts: int) -> tuple[Header, tuple[int, ...]]:
    if "Header" not in f:
        raise ValueError("Missing AREPO Header.")
    attrs = f["Header"].attrs
    params = f["Parameters"].attrs if "Parameters" in f else {}
    if any(_scalar(src.get("ComovingIntegrationOn", 1), "ComovingIntegrationOn") != 1 for src in (attrs, params)):
        raise ValueError("Only cosmological AREPO snapshots are supported.")
    if int(_numbers(attrs, "NumFilesPerSnapshot", integer=True)) != parts:
        raise ValueError("NumFilesPerSnapshot disagrees with the number of AREPO parts.")
    total = _numbers(attrs, "NumPart_Total", vector=True, integer=True)
    high = (
        _numbers(attrs, "NumPart_Total_HighWord", vector=True, integer=True)
        if "NumPart_Total_HighWord" in attrs
        else (0,) * 6
    )
    counts = tuple(int(lo) + (int(hi) << 32) for lo, hi in zip(total, high, strict=True))
    local = tuple(map(int, _numbers(attrs, "NumPart_ThisFile", vector=True, integer=True)))
    masses = tuple(map(float, _numbers(attrs, "MassTable", vector=True)))

    def positive(key: str) -> float:
        value = float(_numbers(attrs if key in attrs else params, key))
        if value <= 0:
            raise ValueError(f"Expected positive AREPO {key}.")
        return value

    for key in ("BoxSize", "HubbleParam", "UnitLength_in_cm", "UnitMass_in_g", "UnitVelocity_in_cm_per_s"):
        if (
            key in attrs
            and key in params
            and not np.isclose(positive(key), float(_numbers(params, key)), rtol=1e-7, atol=0)
        ):
            raise ValueError(f"Inconsistent AREPO Header and Parameters for {key}.")
    a = positive("Time")
    if "ExpansionFactor" in attrs and not np.isclose(a, positive("ExpansionFactor"), rtol=1e-6, atol=0):
        raise ValueError("Inconsistent AREPO Time and ExpansionFactor.")
    if "Redshift" in attrs and not np.isclose(a * (1 + _scalar(attrs["Redshift"], "Redshift")), 1, rtol=1e-6):
        raise ValueError("Inconsistent AREPO Time and Redshift.")

    # Use AREPO's rounded reference constants to retain exactly 10^10
    # solar masses per h for a conventional TNG code mass.
    length = positive("UnitLength_in_cm") / _KPC_CM
    mass = positive("UnitMass_in_g") / _MSOL_G
    velocity = positive("UnitVelocity_in_cm_per_s") / _KMS_CGS
    return Header(counts, masses, a, positive("HubbleParam"), positive("BoxSize"), length, mass, velocity), local


@dataclass(frozen=True)
class Column:
    """The raw pynbody unit, detached output unit and optional file assertions."""

    raw: Any
    target: Any
    a: float
    h: float
    dimensions: tuple[int, int, int] | None = None
    cgs: float | None = None

    def scale(self, header: Header) -> float:
        return self.raw.ratio(self.target, a=header.a, h=header.h)

    def validate(self, ds: Any, name: str) -> None:
        expected = {"a_scaling": self.a, "h_scaling": self.h}
        if self.dimensions is not None:
            expected["length_scaling"], expected["mass_scaling"], expected["velocity_scaling"] = self.dimensions
        if self.cgs is not None:
            expected["to_cgs"] = self.cgs
        elif self.dimensions == (0, 0, 0) and "to_cgs" in ds.attrs:
            # AREPO uses either a zero sentinel or a factor of one.
            if _scalar(ds.attrs["to_cgs"], "to_cgs") not in (0, 1):
                raise ValueError(f"Inconsistent to_cgs for {name}.")
        for key, value in expected.items():
            if key in ds.attrs and not np.isclose(_scalar(ds.attrs[key], key), value, atol=0, rtol=1e-6):
                raise ValueError(f"Inconsistent {key} for {name}.")


def _scalar(value: Any, key: str) -> float:
    arr = np.asarray(value)
    if arr.shape or arr.dtype.kind not in "iuf" or not np.isfinite(arr):
        raise ValueError(f"Invalid scalar attribute {key}.")
    return float(arr)


def mapped_column(header: Header, aliases: tuple[str, ...]) -> tuple[str, Column | None]:
    """Pick a convention among the native mapper's names, independently of alias order."""
    for key in aliases:
        if key in _BUILTINS:
            return key, column(header, key, {})
        if key in _GAS_SCALARS:
            unit = units.K if key == "Temperature" else units.Unit("1")
            return key, Column(unit, unit, 0, 0, (0, 0, 0))
    return aliases[0], None


def column(header: Header, name: str, extra: Mapping[str, Any]) -> Column:
    """Represent the AREPO code-unit basis in pynbody units, including a and h."""
    if name in _DIMENSIONLESS:
        return Column(units.Unit("1"), units.Unit("1"), 0, 0, (0, 0, 0))
    if name not in _BUILTINS:
        if name not in extra:
            raise ValueError(f"Supply the original unit for {name} in field_units.")
        raw = units.Unit(extra[name])
        target, a, h = split_cosmological_unit(raw)
        return Column(raw, target, float(a), float(h))
    length, mass, speed = header.length, header.mass, header.velocity
    key = "Masses" if name in _MASS else "Coordinates" if name == "CenterOfMass" else name
    target, factor, a, h, dimensions, cgs = {
        "Masses": ("Msol", mass, 0, -1, (0, 1, 0), _MSOL_G),
        "Coordinates": ("kpc", length, 1, -1, (1, 0, 0), _KPC_CM),
        "Velocities": ("km s^-1", speed, Fraction(1, 2), 0, (0, 0, 1), _KMS_CGS),
        "Density": ("Msol kpc^-3", mass / length**3, -3, 2, (-3, 1, 0), _MSOL_G / _KPC_CM**3),
        "InternalEnergy": ("km^2 s^-2", speed**2, 0, 0, (0, 0, 2), _KMS_CGS**2),
        "StarFormationRate": ("Msol yr^-1", 1, 0, 0, (-1, 1, 1), _MSOL_G / 31557600),
    }[key]
    physical = units.Unit(target)
    raw = factor * physical * units.a**a * units.h**h
    return Column(raw, physical, float(a), h, dimensions, factor * cgs)


UNIT_ATTRIBUTES = ("length_scaling", "mass_scaling", "velocity_scaling", "a_scaling", "h_scaling", "to_cgs")


class Signature(NamedTuple):
    shape: tuple[int, ...]
    dtype: np.dtype
    scaling: tuple[float, ...] = ()


def schema(ds: Any, name: str, count: int, column: Column | None) -> Signature:
    shape = getattr(ds, "shape", None)
    if (
        not shape
        or shape[0] != count
        or len(shape) > 2
        or (len(shape) == 2 and not shape[1])
        or ds.dtype.kind not in ("iu" if name in _IDS else "iuf")
    ):
        raise ValueError(f"Invalid AREPO shape or dtype for {name}.")
    if name in _VECTORS and shape[1:] != (3,):
        raise ValueError(f"Expected three components for {name}.")
    if name in (_BUILTINS | _GAS_SCALARS) - _VECTORS - {"GFM_Metals"} and len(shape) != 1:
        raise ValueError(f"Expected scalar AREPO field {name}.")
    if column is not None:
        column.validate(ds, name)
        return Signature(shape[1:], ds.dtype)
    # Native self-described fields take the representative dataset's units.
    # Require all contributing datasets to agree before using that shortcut.
    scaling = tuple(_scalar(ds.attrs[k], k) for k in UNIT_ATTRIBUTES if k in ds.attrs)
    if scaling and (len(scaling) != len(UNIT_ATTRIBUTES) or scaling[-1] < 0):
        raise ValueError(f"Incomplete or invalid AREPO units for {name}.")
    return Signature(shape[1:], ds.dtype, scaling)
