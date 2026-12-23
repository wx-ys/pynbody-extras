"""Intrinsic stellar spectral luminosities from pynbody single-population tables."""

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pynbody import units
from pynbody.analysis import luminosity
from pynbody.array import SimArray

__all__ = ["population_rgb"]

_LNU = "erg s^-1 Hz^-1"


def _vector(data: Any, name: str, target: str) -> np.ndarray:
    if np.ma.is_masked(data):
        raise ValueError(f"{name} cannot contain masked entries.")
    if np.ma.isMaskedArray(data):
        data = data.data
    raw = np.asarray(data)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError(f"Supply one real {name} per stellar particle.")
    values = np.asarray(raw, dtype=float)
    if units.has_unit(data):
        try:
            values = values * data.units.ratio(target, **data.conversion_context())
        except units.UnitsException as exc:
            raise ValueError(f"{name} needs units convertible to {target}.") from exc
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return values


def _outside(
    table: luminosity.SSPTable, band: str, age: np.ndarray, metals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # pynbody 2.8 offers public interpolation but no range query. Only this
    # diagnostic needs the log grids. Multi-table bands may have distinct grids.
    try:
        while isinstance(table, luminosity.MultiSSPTable):
            table = table._bandpass_to_table[band]
        ages, abundances = table._ages, table._metallicities
    except AttributeError as exc:
        raise TypeError("Expected a pynbody SSP table with age and metallicity grids.") from exc
    return (age < ages.min()) | (age > ages.max()), (metals < abundances.min()) | (metals > abundances.max())


def population_rgb(
    age: Any,
    metallicity: Any,
    initial_mass: Any,
    *,
    bands: Sequence[str] = ("i", "r", "g"),
    table: luminosity.SSPTable | None = None,
    bounds: Literal["clip", "raise"] = "clip",
) -> SimArray:
    """Synthesize intrinsic spectral luminosities for three AB bands in RGB order.

    Each particle represents one coeval population. Supply matched 1-D
    vectors of stellar ages in years, absolute metal mass fractions Z in
    [0, 1], and stellar masses at formation in Msol. Pynbody arrays with
    convertible units are accepted. The caller must convert formation
    times or scale factors to ages before calling.

    Use the active pynbody SSP table or supply one explicitly. The default
    bands are LSST i, r, g. Pynbody interpolates absolute magnitude per
    initial solar mass in log age and log Z. With bounds="clip", values
    outside each grid, including zero ages or Z, use that band's nearest
    edge and issue a warning. Use bounds="raise" to reject any clipping.
    Negative ages, metallicities and masses are always invalid.

    The (N, 3) result is rest-frame L_nu in erg/s/Hz before foreground
    extinction or distance dimming. The AB normalization is the table's
    zero-magnitude flux density multiplied by 4 pi (10 pc)^2.
    """
    if bounds not in ("raise", "clip"):
        raise ValueError("Choose bounds='clip' or bounds='raise'.")
    if table is None:
        table = luminosity.get_current_ssp_table()
    if not isinstance(table, luminosity.SSPTable):
        raise TypeError("Supply a pynbody SSP table.")
    if (
        not isinstance(bands, Sequence)
        or len(bands) != 3
        or not all(isinstance(b, str) and b in table.bands for b in bands)
    ):
        raise ValueError("Supply three band names from the selected SSP table.")

    years = _vector(age, "age", "yr")
    metals = _vector(metallicity, "metallicity", "1")
    masses = _vector(initial_mass, "initial_mass", "Msol")
    if years.shape != masses.shape or metals.shape != masses.shape:
        raise ValueError("Stellar age, metallicity and initial_mass must have the same length.")
    if np.any(metals > 1):
        raise ValueError("Supply metallicity as an absolute metal mass fraction between zero and one.")

    with np.errstate(divide="ignore"):
        log_age, log_z = np.log10(years), np.log10(metals)
    outside_age = np.zeros(len(masses), dtype=bool)
    outside_z = np.zeros(len(masses), dtype=bool)
    normalizations = []
    for band in bands:
        try:
            normalizations.append(table.get_spectral_density_normalization(band).ratio(_LNU))
        except ValueError as exc:
            raise ValueError(f"Band {band!r} needs an AB flux calibration.") from exc
        oa, oz = _outside(table, band, log_age, log_z)
        outside_age |= oa
        outside_z |= oz
    if outside_age.any() or outside_z.any():
        message = (
            f"SSP grids exclude {outside_age.sum()} ages and {outside_z.sum()} metallicities in at least one band."
        )
        if bounds == "raise":
            raise ValueError(message)
        warnings.warn(message + " Clipping to the respective grid edges.", UserWarning, stacklevel=2)

    rgb = np.empty((len(masses), 3))
    for channel, (band, norm) in enumerate(zip(bands, normalizations, strict=True)):
        # SSPTable.interpolate clips both log vectors in place. Give each
        # band its own copies so a narrower grid cannot affect other bands.
        mag = table.interpolate(log_age.copy(), log_z.copy(), band)
        rgb[:, channel] = masses * norm * 10.0 ** (-0.4 * mag)
    if not np.isfinite(rgb).all() or np.any(rgb < 0):
        raise ValueError("Spectral luminosities must be finite and nonnegative.")
    return SimArray(rgb, _LNU, copy=False)
