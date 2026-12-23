"""Optically thin X-ray observables on a physical Voronoi detector."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import properties
from pynbodyext.calculate import view
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import Camera, VoronoiVolume
from pynbodyext.util.arrays import array_unit_source, scalar_in_units


def _positive(value: Any, unit: str, name: str) -> float:
    if value is None or np.ma.is_masked(value):
        raise ValueError(f"Supply an explicit positive {name}.")
    result = scalar_in_units(value, unit, name)
    if result <= 0:
        raise ValueError(f"Supply a positive {name}.")
    return result


@dataclass(frozen=True, eq=False)
class XRayMaps:
    """Band maps in detector order and an emission eligibility mask in site order.

    Energy and photon intensities are per second, square cm and steradian.
    Temperature is the energy-emissivity weighted mean in K.
    """

    camera: Camera
    redshift: float
    limits_keV: dict[str, tuple[float, float]]
    energy: dict[str, ImageData]
    photon: dict[str, ImageData]
    temperature: dict[str, ImageData]
    valid: np.ndarray

    def hardness(self, soft: str = "soft", hard: str = "hard", *, photon: bool = False) -> ImageData:
        """Return (hard - soft)/(hard + soft), NaN where neither band emits."""
        if soft == hard or not isinstance(photon, bool):
            raise ValueError("Choose distinct bands and a boolean photon flag.")
        maps = self.photon if photon else self.energy
        s, h = maps[soft].data, maps[hard].data
        ratio = np.divide(h - s, h + s, out=np.full_like(h, np.nan), where=h + s > 0)
        return maps[soft].with_data(ratio, units="1", label="Photon hardness" if photon else "Energy hardness")

    def expected_counts(self, band: str, *, area: Any, exposure: Any, distance: Any = None) -> ImageData:
        """Ideal photon counts with constant area (cm²) and exposure (s).

        Orthographic cameras require an angular diameter distance (bare kpc)
        and use the small-angle approximation. Radial cameras already supply
        solid angles. No absorption, PSF, background or noise is included.
        """
        scale = _positive(area, "cm^2", "area") * _positive(exposure, "s", "exposure")
        if self.camera.projection == "orthographic":
            d = _positive(distance, "kpc", "distance")
            x, y = (np.asarray(edge.in_units("kpc")) for edge in self.camera.edges)
            omega = np.outer(np.diff(y) / d, np.diff(x) / d)
        else:
            if distance is not None:
                raise ValueError("A radial camera already specifies pixel solid angle. Omit distance.")
            omega = np.asarray(self.camera.solid_angle).T
        image = self.photon[band]
        if not np.isfinite(scale) or not np.isfinite(omega).all():
            raise ValueError("Nonfinite exposure factor or solid angle.")
        values = np.where(omega > 0, image.data * scale * omega, 0.0)
        return image.with_data(values, units="1", label=f"Expected counts ({band})")


def _selected(values: Any, keep: np.ndarray, unit: str) -> np.ndarray:
    if np.ma.is_masked(values):
        raise ValueError("Use include to exclude sites and supply unmasked arrays.")
    values = array_unit_source(values)
    raw = np.asarray(values)
    if raw.shape not in ((), keep.shape) or raw.dtype.kind not in "iuf":
        raise ValueError("Supply numeric scalars or columns of shape (n_sites,).")
    data = np.broadcast_to(raw, keep.shape)[keep].astype(float, copy=False)
    if units.has_unit(values):
        data = data * values.units.ratio(unit)
    return data


def xray_maps(
    camera: Camera,
    sites: Any,
    table: Mapping[str, Any],
    *,
    temperature: Any,
    electron_density: Any,
    hydrogen_density: Any,
    metallicity: Any = None,
    include: Any = None,
    bounds: str = "raise",
    boxsize: Any = None,
    batch_size: int = 4096,
) -> XRayMaps:
    """Project all bands of a compressed spectrum in one camera traversal.

    Sites and boxsize use physical kpc. Supply K, cm^-3, cm^-3 and Z/Zsun.
    With include=False for a site the cell retains its geometry and emits
    zero. Use bounds="zero" to explicitly suppress out-of-table samples.
    Every band uses the same redshift and gas selection. The table already
    incorporates the energy band shift. Apply only surface brightness dimming.
    """
    keep = np.ones(len(sites), dtype=bool) if include is None else np.asarray(include)
    if keep.dtype.kind != "b" or keep.shape != (len(sites),) or np.ma.is_masked(include):
        raise ValueError("include must be a boolean vector with one entry per site.")
    if bounds not in ("raise", "zero"):
        raise ValueError("Choose bounds='raise' or 'zero' for camera observations.")
    temp = _selected(temperature, keep, "K")
    ne = _selected(electron_density, keep, "cm^-3")
    nh = _selected(hydrogen_density, keep, "cm^-3")
    metal = None if metallicity is None else _selected(metallicity, keep, "1")
    redshift = float(table["redshift"])
    if not np.isfinite(redshift) or redshift < 0 or not table["bands"]:
        raise ValueError("Expected a band table with a finite nonnegative redshift.")
    valid = keep.copy()
    limits = {}
    fields: dict[str, SimArray] = {}
    request = view(camera)
    for i, (name, spec) in enumerate(table["bands"].items()):
        emission = properties.xray_emissivity(table, temp, ne, nh, metallicity=metal, band=name, bounds=bounds)
        valid[keep] &= emission["valid"]
        limits[name] = tuple(spec["limits_keV"])
        for key in ("energy", "photon"):
            column = np.zeros(len(keep))
            column[keep] = emission[key]
            field = f"{key}_{i}"
            fields[field] = SimArray(column, emission[key].units)
            request = request.integral(field, name=field)
        request = request.mean("temperature", weight=f"energy_{i}", name=f"temperature_{i}")
    t = np.zeros(len(keep))
    t[keep] = temp
    fields["temperature"] = SimArray(t, "K")
    data = request.apply(VoronoiVolume(sites, boxsize=boxsize, **fields), batch_size=batch_size)

    def intensity(key: str, power: int, unit: str) -> dict[str, ImageData]:
        result = {}
        for i, name in enumerate(limits):
            image = data.image(f"{key}_{i}")
            factor = units.Unit(image.units).ratio(unit) / (4 * np.pi * (1 + redshift) ** power)
            result[name] = image.with_data(image.data * factor, units=unit + " sr^-1", label=f"{name} {key} intensity")
        return result

    return XRayMaps(
        camera,
        redshift,
        limits,
        intensity("energy", 4, "erg s^-1 cm^-2"),
        intensity("photon", 3, "s^-1 cm^-2"),
        {name: data.image(f"temperature_{i}") for i, name in enumerate(limits)},
        valid,
    )
