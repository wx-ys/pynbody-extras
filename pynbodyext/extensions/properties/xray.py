"""Band-integrated luminosities from optically thin plasma spectra."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.bins.measurements.projection import pixels
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels.observation import source_redshift
from pynbodyext.util._integers import is_integer
from pynbodyext.util._particle_fields import gas_scalar, gas_volume, particle_field
from pynbodyext.util.arrays import array_unit_source, quantity_scale, required_array

__all__ = ["XRayBands", "apec_band_table", "xray_band_table", "xray_emissivity"]

_KEV = units.Unit("keV").ratio("erg")
_SPECTRAL = "erg cm^3 s^-1 keV^-1"


def _values(field: Any, target: str, name: str) -> np.ndarray:
    if np.ma.is_masked(field):
        raise ValueError(f"{name} cannot be masked.")
    field = array_unit_source(field)
    array = np.asarray(field)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have real numeric entries.")
    values = array.astype(float, copy=False)
    if units.has_unit(field):
        values = values * quantity_scale(field, target)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must have finite nonnegative entries.")
    return values


def _axis(field: Any, target: str, name: str) -> np.ndarray:
    grid = _values(field, target, name)
    if grid.ndim != 1 or grid.size < 2 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must have at least two positive increasing samples.")
    return grid


def _support(field: Any, target: str, grid: np.ndarray | None, **context: float) -> np.ndarray | None:
    """Express both table endpoints in the caller's units for an exact comparison."""
    if grid is None:
        return None
    source = array_unit_source(field)
    if not units.has_unit(source) or source.units == units.Unit(target):
        return None
    # Table axes are physical. Convert back with the calibration of the raw
    # column, taking only missing cosmological factors from the live frame.
    if hasattr(source, "conversion_context"):
        context.update(source.conversion_context())
    return grid[[0, -1]] * units.Unit(target).ratio(source.units, **context)


def _align(values: np.ndarray, raw: np.ndarray, support: np.ndarray | None, grid: np.ndarray | None) -> np.ndarray:
    """Anchor exact source endpoints without clipping a genuine excursion."""
    if support is None or grid is None:
        return values
    for index, direction in ((0, -np.inf), (-1, np.inf)):
        edge = grid[index]
        values[raw == support[index]] = edge
        # A distinct exterior value may itself round onto the boundary.
        outside = raw < support[index] if index == 0 else raw > support[index]
        values[outside & (values == edge)] = np.nextafter(edge, direction)
    return values


def xray_band_table(
    temperature: Any,
    energy_edges: Any,
    emissivity: Any,
    *,
    bands: Mapping[str, Any] | None = None,
    hydrogen_density: Any = None,
    metal_emissivity: Any = None,
    redshift: float = 0.0,
) -> dict[str, Any]:
    """Compress an explicit differential energy coefficient table into bands.

    Parameters
    ----------
    temperature : array-like
        Positive temperature knots in K.
    energy_edges : array-like
        Positive rest-frame channel edges in keV.
    emissivity : array-like
        Differential energy coefficients in erg cm³/s/keV.
    bands : mapping, optional
        Names mapped to observer energy limits in keV.
    hydrogen_density : array-like, optional
        Hydrogen number-density knots in cm^-3.
    metal_emissivity : array-like, optional
        Additive solar metal term with the same shape and units.
    redshift : float, default 0
        Source redshift relative to the observer.

    Returns
    -------
    dict
        Band coefficients and interpolation axes for xray_emissivity.

    See Also
    --------
    xray_emissivity : Evaluate the plasma emissivity at intermediate temperatures.

    Notes
    -----
    Temperature (K), optional hydrogen nucleus density (cm^-3), and energy
    (keV) are increasing, positive axes. Coefficients in erg cm^3/s/keV
    multiply n_e n_H. Their shape is (nT, [nH,] nE-1), constant per channel.
    Optional additive metal coefficients are per solar metallicity.
    Observed band limits in keV are multiplied by 1+z before integration.
    Photon rates integrate the reciprocal photon energy over each overlap.
    The returned plain mapping is small enough to retain in recipe keys.

    Examples
    --------
    Integrate one 1 keV channel, then evaluate the lower temperature knot.

    >>> import numpy as np
    >>> from pynbodyext.properties import xray_band_table, xray_emissivity
    >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    >>> out = xray_emissivity(table, 1e6, 1, 1)
    >>> np.testing.assert_allclose(out["energy"], 1)
    """
    return _compress(
        temperature, energy_edges, emissivity, bands, hydrogen_density, metal_emissivity, redshift, apec=False
    )


def _compress(
    temperature: Any,
    energy_edges: Any,
    emissivity: Any,
    bands: Mapping[str, Any] | None,
    hydrogen_density: Any,
    metal_emissivity: Any,
    redshift: float,
    *,
    apec: bool,
) -> dict[str, Any]:
    t = _axis(temperature, "K", "temperature")
    e = _axis(energy_edges, "keV", "energy_edges")
    nh = None if hydrogen_density is None else _axis(hydrogen_density, "cm^-3", "hydrogen_density")
    redshift = source_redshift(redshift)
    if bands is None:
        bands = {"soft": (0.5, 2.0), "hard": (2.0, 8.0)}
    if not bands or not isinstance(bands, Mapping):
        raise ValueError("Supply one or more named bands.")
    spectra = [_values(emissivity, _SPECTRAL, "emissivity")]
    if metal_emissivity is not None:
        spectra.append(_values(metal_emissivity, _SPECTRAL, "metal_emissivity"))
    shape = (len(t), len(e) - 1) if nh is None else (len(t), len(nh), len(e) - 1)
    if any(a.shape != shape for a in spectra):
        raise ValueError(f"Expected spectral coefficients with shape {shape}.")
    data: dict[str, Any] = {}
    for name, limits in bands.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each band needs a name.")
        bounds = _axis(limits, "keV", "band limits")
        if len(bounds) != 2:
            raise ValueError("Supply two limits for each band.")
        observed = e[[0, -1]] / (1 + redshift)
        bounds = _align(bounds, np.asarray(limits), _support(limits, "keV", observed), observed)
        lo, hi = _align(bounds * (1 + redshift), bounds, observed, e)
        if lo < e[0] or hi > e[-1]:
            raise ValueError(f"Source-frame band {name!r} falls outside the energy table.")
        start = np.maximum(lo, e[:-1])
        width = np.maximum(0.0, np.minimum(hi, e[1:]) - start)
        if apec:
            photon = width / (0.5 * (e[:-1] + e[1:]) * _KEV)
        else:
            photon = np.log1p(width / start) / _KEV
        weights = np.column_stack((width, photon))
        coeff = np.concatenate([spec @ weights for spec in spectra], axis=-1)
        if not np.isfinite(coeff).all():
            raise ValueError("Integrated spectral coefficients must be finite.")
        data[name] = {"limits_keV": tuple(map(float, bounds)), "coefficients": tuple(map(float, coeff.ravel()))}
    return {
        "temperature_K": tuple(map(float, t)),
        "hydrogen_cm3": None if nh is None else tuple(map(float, nh)),
        "redshift": float(redshift),
        "metals": metal_emissivity is not None,
        "bands": data,
    }


def apec_band_table(
    path: str | Path, *, bands: Mapping[str, Any] | None = None, redshift: float = 0.0, use_metals: bool = True
) -> dict[str, Any]:
    """Read an explicitly supplied local yt-format APEC v3 HDF5 spectrum.

    Parameters
    ----------
    path : path-like
        Local HDF5 file with APEC version 3 metadata, energies and temperature
        grid.
    bands : mapping, optional
        Band names mapped to observer energy intervals in keV.
    redshift : float, default 0
        Source redshift relative to the observer.
    use_metals : bool, default True
        Read the solar metal component as well as primordial emission.

    Returns
    -------
    dict
        Integrated band limits, coefficients and redshift for repeated
        interpolation.

    See Also
    --------
    xray_band_table : Integrate generic differential coefficients with a different interpolation convention.

    Notes
    -----
    The optically thin, collisionally ionized plasma coefficients multiply
    physical electron and hydrogen nucleus number densities. Supply named
    observed bands in keV (default soft 0.5–2 and hard 2–8). Integration
    uses source intervals multiplied by 1+redshift. For the photon rates,
    each overlapping energy channel uses its original midpoint in erg.

    Return a compact table for xray_emissivity or XRayBands. With metals
    enabled, both require a metallicity in solar units. All coefficients
    enter the recipe. Neither replay nor evaluation reopens the HDF5 file.

    Examples
    --------
    Use an empty temporary directory tmp_path. This minimal synthetic HDF5 file
    tests band integration only.

    >>> import numpy as np
    >>> from pynbodyext.properties import apec_band_table, xray_emissivity
    >>> import h5py
    >>> path = tmp_path / "example-apec.h5"
    >>> with h5py.File(path, "x") as f:
    ...     f.attrs["version"] = 3
    ...     f["log_T"] = [6.0, 8.0]
    ...     f["E"] = [0.5, 1.5, 2.0]
    ...     f["emissivity_primordial"] = [[1.0, 0.0], [9.0, 0.0]]
    >>> bands = {"soft": (0.5, 1.5)}
    >>> table = apec_band_table(path, bands=bands, use_metals=False)
    >>> np.testing.assert_allclose(xray_emissivity(table, 1e7, 1, 1)["energy"], 3)
    """
    import h5py

    if not isinstance(use_metals, bool):
        raise TypeError("Use a boolean for use_metals.")

    def read(f: h5py.File, name: str, expected: str) -> np.ndarray:
        if not isinstance(f.get(name, getlink=True), h5py.HardLink):
            raise ValueError(f"Expected a local APEC dataset {name}.")
        ds = f[name]
        if not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external or ds.dtype.kind not in "iuf":
            raise ValueError(f"Expected embedded numeric values for {name}.")
        label = ds.attrs.get("units", expected)
        if isinstance(label, bytes):
            label = label.decode("ascii")
        if label != expected:
            raise ValueError(f"Expected {expected} units for {name}.")
        return np.asarray(ds[...], dtype=float)

    with h5py.File(path, "r") as f:
        version = f.attrs.get("version")
        if not isinstance(version, (int, np.integer)) or version != 3 or "log_nH" in f:
            raise ValueError("Expected a temperature-only APEC version 3 table.")
        log_t = read(f, "log_T", "log (K)")
        edges = read(f, "E", "keV")
        spectral = "erg*cm**3/s/keV"
        primordial = read(f, "emissivity_primordial", spectral)
        metal = read(f, "emissivity_metals", spectral) if use_metals else None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        temperature = 10.0**log_t
    model = _compress(temperature, edges, primordial, bands, None, metal, redshift, apec=True)
    model["model"] = "apec_v3"
    return model


def _brackets(grid: np.ndarray, values: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    if np.any((values < grid[0]) | (values > grid[-1])):
        raise ValueError(f"{name} is outside the spectral table. Select gas within its physical range.")
    left = np.searchsorted(grid, values, side="right").clip(1, len(grid) - 1) - 1
    log_grid = np.log(grid)
    fraction = (np.log(values) - log_grid[left]) / (log_grid[left + 1] - log_grid[left])
    return left, fraction[:, None]


def _interpolate(
    coeff: np.ndarray, t: tuple[np.ndarray, np.ndarray], h: tuple[np.ndarray, np.ndarray] | None, *, apec: bool
) -> np.ndarray:
    i, w = t
    if h is None:
        left, right = coeff[i], coeff[i + 1]
        result = (1 - w) * left + w * right
        if apec:
            # Keep exact tabulated nodes. A zero endpoint cannot be logged.
            use = (left > 0) & (right > 0) & (w > 0) & (w < 1)
            fraction = np.broadcast_to(w, use.shape)[use]
            result[use] = np.exp((1 - fraction) * np.log(left[use]) + fraction * np.log(right[use]))
        return result
    j, f = h
    low = (1 - w) * coeff[i, j] + w * coeff[i + 1, j]
    high = (1 - w) * coeff[i, j + 1] + w * coeff[i + 1, j + 1]
    return (1 - f) * low + f * high


def _rates(
    coefficients: np.ndarray,
    t: tuple[np.ndarray, np.ndarray],
    h: tuple[np.ndarray, np.ndarray] | None,
    metals: np.ndarray | None,
    *,
    apec: bool,
) -> np.ndarray:
    rates = _interpolate(coefficients, t, h, apec=apec)
    if metals is None:
        return rates
    return rates[:, :2] + metals[:, None] * rates[:, 2:]


def _column(field: Any, target: str) -> tuple[np.ndarray, float]:
    source = array_unit_source(field)
    data = np.asarray(field)
    if data.dtype.kind not in "iuf":
        raise ValueError("Supply real scalar or array values.")
    if np.ma.is_masked(field):
        data = np.ma.asarray(field, dtype=float).filled(np.nan)
    scale = quantity_scale(source, target) if units.has_unit(source) else 1.0
    return data, float(scale)


def _gas_columns(
    temperature: Any, electron_density: Any, hydrogen_density: Any, metallicity: Any
) -> list[tuple[np.ndarray, float]]:
    """Broadcast scalars as zero-stride views. Preserve strided inputs for chunked conversion."""
    columns = [_column(temperature, "K"), _column(electron_density, "cm^-3"), _column(hydrogen_density, "cm^-3")]
    if metallicity is not None:
        columns.append(_column(metallicity, "1"))
    shapes = {a.shape for a, _ in columns if a.ndim}
    if len(shapes) > 1:
        raise ValueError("All non-scalar gas fields must have the same shape.")
    output_shape = next(iter(shapes), ())
    return [(np.broadcast_to(a, output_shape), scale) for a, scale in columns]


def _is_apec(table: Mapping[str, Any]) -> bool:
    if "model" not in table:
        return False
    if table["model"] != "apec_v3" or table["hydrogen_cm3"] is not None:
        raise ValueError("Unsupported spectral model or density axis.")
    return True


def xray_emissivity(
    table: Mapping[str, Any],
    temperature: Any,
    electron_density: Any,
    hydrogen_density: Any,
    *,
    band: str = "soft",
    metallicity: Any = None,
    bounds: str = "raise",
    batch_size: int = 262144,
) -> dict[str, Any]:
    """Evaluate source-frame energy and photon emission per physical volume.

    Parameters
    ----------
    table : mapping
        Integrated coefficients from xray_band_table or apec_band_table.
    temperature : array-like
        Positive plasma temperature in K.
    electron_density, hydrogen_density : array-like
        Electron and hydrogen nucleus number densities in cm^-3.
    band : str, default "soft"
        Name of a band in the table.
    metallicity : array-like, optional
        Abundance in solar units for tables with a metal contribution.
    bounds : {"raise", "nan", "zero"}
        Policy for unsupported plasma conditions.
    batch_size : int, default 262144
        Maximum samples per interpolation batch.

    Returns
    -------
    dict
        Energy (erg cm^-3 s^-1) and photon (cm^-3 s^-1) rates and valid mask,
        matching the input sample shape.

    See Also
    --------
    XRayBands : Sum particle luminosities using the same coefficients.

    Notes
    -----
    Supply a compact apec_band_table or xray_band_table, positive temperature
    (K), nonnegative electron and hydrogen nucleus densities (cm^-3) and,
    for a metal table, nonnegative metallicity (Z/Zsun). Scalars broadcast
    over matching arrays. Batching bounds the size of interpolation buffers.

    APEC uses log coefficients in log T, linearly joining a zero coefficient.
    Generic spectra retain linear coefficients in log T and optional log nH.
    Multiply the independently interpolated components by n_e n_H. No volume,
    distance, absorption, angular or detector factors are included.

    Return energy (erg cm^-3 s^-1), photon (cm^-3 s^-1) and a boolean valid
    mask. The default raises on invalid samples and out-of-table coordinates.
    With bounds="nan" both become NaN. With bounds="zero" only physically
    valid out-of-table coordinates are zeroed. Either replacement sets valid
    to False. A band outside the tabulated energy grid fails at table creation.

    Examples
    --------
    Interpolate midway in log temperature with both number densities at 1 cm^-3.

    >>> import numpy as np
    >>> from pynbodyext.properties import xray_emissivity, xray_band_table
    >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    >>> out = xray_emissivity(table, 1e7, 1, 1)
    >>> np.testing.assert_allclose(out["energy"], 5)
    """
    if bounds not in ("raise", "nan", "zero"):
        raise ValueError("Choose bounds='raise', 'nan' or 'zero'.")
    if not is_integer(batch_size, 1):
        raise ValueError("Use a positive integer batch_size.")
    if not isinstance(table, Mapping) or band not in table.get("bands", {}):
        raise ValueError("Choose a band from a compressed spectral table.")
    if table["metals"] != (metallicity is not None):
        raise ValueError("A metal table and metallicity in solar units must be supplied together.")
    tg = _axis(table["temperature_K"], "K", "temperature")
    hg = None if table["hydrogen_cm3"] is None else _axis(table["hydrogen_cm3"], "cm^-3", "hydrogen density")
    shape = (len(tg),) if hg is None else (len(tg), len(hg))
    rates = _values(table["bands"][band]["coefficients"], "1", "coefficients").reshape(
        *shape, 2 if metallicity is None else 4
    )
    apec = _is_apec(table)
    inputs = _gas_columns(temperature, electron_density, hydrogen_density, metallicity)
    temperature_limits = _support(temperature, "K", tg)
    density_limits = _support(hydrogen_density, "cm^-3", hg)
    output_shape = inputs[0][0].shape
    count = inputs[0][0].size
    energy = np.full(count, np.nan if bounds == "nan" else 0.0)
    photon = energy.copy()
    valid = np.empty(count, dtype=bool)
    for start in range(0, count, int(batch_size)):
        rows = slice(start, min(start + int(batch_size), count))
        samples = [np.asarray(a.flat[rows], dtype=float) for a, _ in inputs]
        temp, ne, nh, *extra = [raw * scale for raw, (_, scale) in zip(samples, inputs, strict=True)]
        _align(temp, samples[0], temperature_limits, tg)
        _align(nh, samples[2], density_limits, hg)
        good = np.isfinite(temp) & (temp > 0) & np.isfinite(ne) & (ne >= 0) & np.isfinite(nh) & (nh >= 0)
        if extra:
            good &= np.isfinite(extra[0]) & (extra[0] >= 0)
        if bounds != "nan" and not good.all():
            raise ValueError("Require finite positive temperature and finite nonnegative densities and metallicity.")
        good &= (temp >= tg[0]) & (temp <= tg[-1])
        if hg is not None:
            good &= (nh >= hg[0]) & (nh <= hg[-1])
        if bounds == "raise" and not good.all():
            raise ValueError("Temperature or hydrogen density is outside the spectral table.")
        valid[rows] = good
        if not good.any():
            continue
        t = _brackets(tg, temp[good], "temperature")
        h = _brackets(hg, nh[good], "hydrogen density") if hg is not None else None
        metals = extra[0][good] if extra else None
        with np.errstate(over="ignore", invalid="ignore"):
            result = _rates(rates, t, h, metals, apec=apec)
            result *= (ne[good] * nh[good])[:, None]
        if not np.isfinite(result).all():
            raise ValueError("Non-finite X-ray emissivity.")
        energy[rows][good] = result[:, 0]
        photon[rows][good] = result[:, 1]
    return {
        "energy": SimArray(energy.reshape(output_shape), "erg cm^-3 s^-1"),
        "photon": SimArray(photon.reshape(output_shape), "cm^-3 s^-1"),
        "valid": valid.reshape(output_shape),
    }


def _hardness(hard: Any, soft: Any) -> SimArray:
    h, s = np.asarray(hard), np.asarray(soft)
    return SimArray(np.divide(h - s, h + s, out=np.full_like(h, np.nan), where=h + s > 0), "1")


@PropertyBase.dataclass
class XRayBands(PropertyBase[dict[str, Any]]):
    """Measure energy and photon luminosities from xray_band_table or apec_band_table.

    Parameters
    ----------
    table : mapping
        Band coefficients from xray_band_table or apec_band_table.
    bins : BinND, optional
        Two Cartesian axes for a map, otherwise sum the whole selection.
    temperature_field : str or GasSpeciesField, default "temp"
        Particle temperatures in K.
    electron_field : str or field, default "ne"
        Electron number density in cm^-3.
    hydrogen_field : str or field, default "nH"
        Hydrogen nucleus number density in cm^-3.
    metallicity_field : str, optional
        Metal abundance in solar units, required for metal tables.
    hardness : pair of str or None
        Soft and hard band names, default ("soft", "hard"). Disable for a single
        band.

    Returns
    -------
    dict
        .run(sim).value contains bands keyed by name with luminosity (erg/s),
        photon_luminosity (1/s), optional brightness maps, and count for the
        selection or each pixel.

    See Also
    --------
    xray_observation : Predict flux and expected detector counts.

    Notes
    -----
    Generic coefficients are interpolated linearly in log T and optional log n_H.
    APEC uses logarithmic coefficients in log T, linear across a zero endpoint.
    Number densities accept field names or matching GasSpecies.field inputs.
    Supply physical number densities and a metallicity in solar units for
    tables with metals. Supply a Cartesian grid for intrinsic brightness
    per steradian. No distance, attenuation, response or dimming is applied.
    Hardness is (hard-soft)/(hard+soft) for the selected pair of band names.
    The recipe retains the dimensionless, nonnegative redshift used to
    compress the observed bands. Changing that calibration requires a
    new band table.

    Sum n_e n_H times the integrated band coefficient times the particle volume
    mass/rho. Select gas with positive density and temperatures within the table.

    Examples
    --------
    Use two gas particles of volume 1 kpc³ each at 10^7 K with ne = nH = 1 cm^-3.
    Use synthetic coefficients to check the normalization.

    >>> import numpy as np
    >>> from pynbodyext.properties import XRayBands, xray_band_table
    >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    >>> out = XRayBands(table, hardness=None)(gas)
    >>> L = out["bands"]["soft"]["luminosity"]
    >>> np.testing.assert_allclose(L.in_units("erg cm^-3 s^-1 kpc^3"), 10)
    """

    signature_name = "pynbodyext.properties.XRayBands"
    signature_version = 2

    table: Mapping[str, Any]
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    metallicity_field: str | None = Param.static(default=None, kw_only=True)
    hardness: tuple[str, str] | None = Param.static(default=("soft", "hard"), kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        check_gas_input(self.temperature_field, "temperature")
        _same_frame(self.bins, "XRayBands")
        if not isinstance(self.table, Mapping) or not self.table.get("bands"):
            raise ValueError("Use xray_band_table or apec_band_table to supply the spectral coefficients.")
        _is_apec(self.table)
        if self.table["metals"] != (self.metallicity_field is not None):
            raise ValueError("A metal table and metallicity_field must be supplied together.")
        if self.hardness is not None and (
            len(self.hardness) != 2
            or len(set(self.hardness)) != 2
            or any(name not in self.table["bands"] for name in self.hardness)
        ):
            raise ValueError("Specify hardness=(soft_name,hard_name) from the bands or None.")
        z = source_redshift(self.table.get("redshift"))
        self.table = deepcopy({**self.table, "redshift": z})
        record_init_value(self, "table", self.table)

    def image(self, band: str, *, field: str = "surface_brightness") -> ImagePlan:
        """Select a source-frame map while retaining the full upstream spectral table.

        Notes
        -----
        Supply projected bins and a named energy band. Choose luminosity
        or photon_luminosity for totals per pixel. The corresponding
        surface_brightness or photon_surface_brightness divides by 4 pi
        times the physical pixel area. These intrinsic values omit
        cosmological dimming and the instrument response.

        Examples
        --------
        Project gas with positions, temperature, mass, density, electron
        and hydrogen number densities onto two columns and one row.

        >>> from pynbodyext.calculate import Bin1D
        >>> from pynbodyext.properties import XRayBands, xray_band_table
        >>> sky = Bin1D("x", edges=[0.0, 1.0, 2.0]) @ Bin1D("y", edges=[0.0, 1.0])
        >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
        >>> plan = XRayBands(table, bins=sky, hardness=None).image("soft", field="luminosity")
        >>> assert plan(gas).shape == (1, 2)
        """
        if self.bins is None:
            raise ValueError("Supply a projected grid to measure X-ray images.")
        if band not in self.table["bands"] or field not in (
            "luminosity",
            "photon_luminosity",
            "surface_brightness",
            "photon_surface_brightness",
        ):
            raise ValueError("Select an existing energy band and a luminosity or surface brightness field.")
        return ProjectionImage(field, band)(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Sum band energy and photon luminosities over the gas selection or by projected pixel."""
        table = params.table
        bins = params.bins
        result: dict[str, Any] = {"redshift": table["redshift"], "bands": {}}
        if bins is not None:
            grid, group, pixel_shape = pixels(sim, bins)
            result.update(grid)
            inside = group >= 0
            indices = group[inside]
            result["count"] = np.bincount(indices, minlength=int(np.prod(pixel_shape))).reshape(pixel_shape)
            area = np.asarray(grid["pixel_area"].in_units("cm^2"))
        else:
            result["count"] = len(sim)

        def total(values: np.ndarray, unit: str) -> SimArray:
            if bins is None:
                sums = values.sum()
            else:
                sums = np.bincount(indices, weights=values[inside], minlength=int(np.prod(pixel_shape))).reshape(
                    pixel_shape
                )
            if not np.isfinite(sums).all():
                raise ValueError("Non-finite luminosity.")
            return SimArray(np.asarray(sums, dtype=float), unit)

        def samples(field: Any, target: str, grid: np.ndarray | None) -> np.ndarray:
            data = particle_field(sim, field) if isinstance(field, str) else field
            source = required_array(data, "X-ray input")
            values = gas_scalar(sim, source, target, role=field if isinstance(field, str) else None)
            support = _support(source, target, grid, **sim.conversion_context())
            return _align(values, np.asarray(source), support, grid)

        tg = _axis(table["temperature_K"], "K", "temperature")
        density = None if table["hydrogen_cm3"] is None else _axis(table["hydrogen_cm3"], "cm^-3", "hydrogen_density")
        nh = samples(params.hydrogen_field, "cm^-3", density)
        em = gas_volume(sim) * samples(params.electron_field, "cm^-3", None) * nh
        temp = samples(params.temperature_field, "K", tg)
        t = _brackets(tg, temp, "temperature")
        h = None
        shape: tuple[int, ...] = (len(tg),)
        if density is not None:
            h = _brackets(density, nh, "hydrogen density")
            shape = (len(tg), len(density))
        metals = gas_scalar(sim, params.metallicity_field, "1") if table["metals"] else None
        for name, band in table["bands"].items():
            coefficients = _values(band["coefficients"], "1", "coefficients").reshape(
                *shape, 2 if metals is None else 4
            )
            rates = _rates(coefficients, t, h, metals, apec=_is_apec(table))
            lum = total(em * rates[:, 0], "erg s^-1")
            photons = total(em * rates[:, 1], "s^-1")
            values = {"luminosity": lum, "photon_luminosity": photons, "limits_keV": band["limits_keV"]}
            if bins is not None:
                values["surface_brightness"] = SimArray(np.asarray(lum) / (4 * np.pi * area), "erg s^-1 cm^-2 sr^-1")
                values["photon_surface_brightness"] = SimArray(
                    np.asarray(photons) / (4 * np.pi * area), "s^-1 cm^-2 sr^-1"
                )
            result["bands"][name] = values
        if params.hardness is not None:
            soft, hard = (result["bands"][name] for name in params.hardness)
            for prefix in ("", "photon_"):
                key = prefix + "luminosity"
                result[prefix + "hardness_ratio"] = _hardness(hard[key], soft[key])
        return result
