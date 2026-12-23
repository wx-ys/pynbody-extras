"""Flat-universe survey paths and flux measurements for a present-day observer."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.integrate import quad

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.params.fields import record_init_value

from ._catalogue import _array
from .columns import _scalar

__all__ = ["XRayObservation", "absorption_path", "observation_geometry", "survey_volume", "xray_observation"]

_C = units.c.in_units("km s^-1")
_SCALE = units.Mpc.ratio("kpc") / units.rad.ratio("arcsec")


def _background(cosmology: Any) -> tuple[float, float]:
    p = cosmology.properties if isinstance(cosmology, SimSnap) else cosmology
    keys = ("h", "omegaM0", "omegaL0")
    if not isinstance(p, Mapping) or any(k not in p for k in keys):
        raise ValueError("Provide h, omegaM0 and omegaL0 in a snapshot or mapping.")
    h, m, v = (_scalar(p[k], "1", k) for k in keys)
    if h <= 0 or min(m, v) < 0 or m > 1 or not np.isclose(m + v, 1.0, atol=1e-8, rtol=0):
        raise ValueError("Require positive h and a flat matter and cosmological constant background.")
    return h, m


def _distance(start: float, stop: float, background: tuple[float, float]) -> float:
    """Radial comoving separation in Mpc, including for close redshift pairs."""
    h, m = background
    return _C / (100 * h) * quad(lambda z: 1 / np.sqrt(m * (1 + z) ** 3 + 1 - m), start, stop)[0]


def _positive(value: Any, unit: str, name: str) -> float:
    number = _scalar(value, unit, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive.")
    return number


def observation_geometry(
    redshift: float,
    *,
    luminosity_distance: Any = None,
    angular_diameter_distance: Any = None,
    angular_scale: Any = None,
    cosmology: Any = None,
) -> dict[str, Any]:
    """Infer distances from a scale, distance or flat matter plus Lambda cosmology.

    Bare distances are Mpc and angular scale is physical kpc per arcsecond.
    Provide a Pynbody snapshot or a mapping with h, omegaM0 and omegaL0
    for cosmology. At z=0 give an explicit local distance or scale.
    The observer is at zero redshift and DL=(1+z)^2 DA.
    """
    z = _scalar(redshift, "1", "redshift")
    if z < 0:
        raise ValueError("Use a nonnegative redshift.")
    if sum(v is not None for v in (luminosity_distance, angular_diameter_distance, angular_scale, cosmology)) != 1:
        raise ValueError("Give exactly one distance, angular scale or cosmology.")
    if cosmology is not None:
        if z == 0:
            raise ValueError("For a local object give an explicit distance or angular scale.")
        da = _distance(0, z, _background(cosmology)) / (1 + z)
    elif luminosity_distance is not None:
        da = _positive(luminosity_distance, "Mpc", "luminosity_distance") / (1 + z) ** 2
    elif angular_diameter_distance is not None:
        da = _positive(angular_diameter_distance, "Mpc", "angular_diameter_distance")
    else:
        da = _positive(angular_scale, "kpc arcsec^-1", "angular_scale") / _SCALE
    return {
        "redshift": z,
        "luminosity_distance": SimArray(da * (1 + z) ** 2, "Mpc"),
        "angular_diameter_distance": SimArray(da, "Mpc"),
        "angular_scale": SimArray(da * _SCALE, "kpc arcsec^-1"),
    }


def absorption_path(z_min: Any, z_max: Any, *, cosmology: Any, coverage: Any = 1.0) -> dict[str, SimArray]:
    """Absorption distance per sightline in a flat matter plus Lambda cosmology.

    Endpoints and coverage broadcast. Coverage is the observed fraction
    of *absorption distance*. For redshift gaps sum the individual observed
    intervals instead. Pass delta_x to column_density_distribution, masking
    columns without observed path.
    """
    _, m = _background(cosmology)
    a, b, f = np.broadcast_arrays(
        *(
            _array(x, name, "1", vector=False)
            for x, name in ((z_min, "z_min"), (z_max, "z_max"), (coverage, "coverage"))
        )
    )
    if not np.all((a >= 0) & (b > a) & np.isfinite(b) & (f >= 0) & (f <= 1)):
        raise ValueError("Require 0 <= z_min < z_max and coverage in [0,1].")
    # Integrate (1+z)^2/E(z). Rationalizing the endpoint difference
    # avoids cancellation over short intervals and handles zero matter.
    lo = 1 + a
    hi = 1 + b
    full = 2 * (b - a) * (lo**2 + lo * hi + hi**2) / (3 * (np.sqrt(m * lo**3 + 1 - m) + np.sqrt(m * hi**3 + 1 - m)))
    return {
        "coverage": SimArray(f.copy(), "1"),
        "full_delta_x": SimArray(full, "1"),
        "delta_x": SimArray(f * full, "1"),
    }


def survey_volume(z_min: float, z_max: float, solid_angle: Any, *, cosmology: Any) -> SimArray:
    """Comoving volume in Mpc³ for a single shell and a fixed field in sr."""
    a, b = _scalar(z_min, "1", "z_min"), _scalar(z_max, "1", "z_max")
    omega = _positive(solid_angle, "sr", "solid_angle")
    if a < 0 or b <= a or omega > 4 * np.pi:
        raise ValueError("Require 0 <= z_min < z_max and solid angle at most 4 pi sr.")
    bg = _background(cosmology)
    lo = _distance(0, a, bg)
    length = _distance(a, b, bg)
    hi = lo + length
    return SimArray(omega * length * (hi**2 + lo * hi + lo**2) / 3, "Mpc^3")


def _observing_distances(geometry: Mapping[str, Any]) -> dict[str, float]:
    z = _scalar(geometry["redshift"], "1", "redshift")
    dl = _positive(geometry["luminosity_distance"], "Mpc", "luminosity_distance")
    da = _positive(geometry["angular_diameter_distance"], "Mpc", "angular_diameter_distance")
    if z < 0 or not np.isclose(dl, da * (1 + z) ** 2, atol=0, rtol=1e-9):
        raise ValueError("Distances must satisfy distance duality for the selected redshift.")
    return {"redshift": z, "luminosity_distance": dl, "angular_diameter_distance": da}


def _footprint(result: Mapping[str, Any], distance: float, aperture: Any, center: Any) -> dict[str, Any]:
    xy = _array(center, "center", "kpc")
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Use a finite pair of physical coordinates for center.")
    if "pixel_area" not in result:
        if aperture is not None:
            raise ValueError("An aperture requires an XRayBands map.")
        return {}
    area = _array(result["pixel_area"], "pixel_area", "kpc^2", vector=False)
    if area.ndim != 2 or not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Require positive finite pixel areas.")
    out = {key: result[key] for key in ("x_axis", "y_axis", "los_axis", "x_edges", "y_edges")}
    out["pixel_solid_angle"] = SimArray(area / (distance * _SCALE) ** 2, "arcsec^2")
    if aperture is not None:
        radius = _positive(aperture, "kpc", "aperture")
        axes = []
        for size, field in zip(area.shape, ("x_edges", "y_edges"), strict=True):
            axis = _array(result[field], field, "kpc")
            if len(axis) != size + 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("Supply ordered edges matching the pixel grid.")
            axes.append((axis[1:] + axis[:-1]) * 0.5)
        out["aperture_mask"] = np.hypot(axes[0][:, None] - xy[0], axes[1][None, :] - xy[1]) <= radius
        out["aperture_solid_angle"] = out["pixel_solid_angle"][out["aperture_mask"]].sum()
    return out


def _fluxes(band: Mapping[str, Any], footprint: Mapping[str, Any], dl: float, z: float) -> dict[str, Any]:
    solid_angle = footprint.get("pixel_solid_angle")
    shape = () if solid_angle is None else solid_angle.shape
    result = {"limits_keV": band["limits_keV"]}
    for name, field, unit, factor in (
        ("energy", "luminosity", "erg s^-1", 1),
        ("photon", "photon_luminosity", "s^-1", 1 + z),
    ):
        lum = _array(band[field], field, unit, vector=False)
        if lum.shape != shape or not np.isfinite(lum).all() or np.any(lum < 0):
            raise ValueError("Require finite nonnegative luminosities matching the map or scalar.")
        flux = SimArray(lum * factor / (4 * np.pi * (dl * units.Mpc.ratio("cm")) ** 2), unit + " cm^-2")
        result[name + "_flux"] = flux
        result["total_" + name + "_flux"] = flux.sum()
        if solid_angle is not None:
            result[name + "_surface_brightness"] = flux / solid_angle
        if "aperture_mask" in footprint:
            result["aperture_" + name + "_flux"] = flux[footprint["aperture_mask"]].sum()
    return result


def _response(effective_area: Any, exposure: Any) -> tuple[dict[str, float] | None, float | None]:
    if effective_area is None and exposure is None:
        return None, None
    if exposure is None or not isinstance(effective_area, Mapping) or not effective_area:
        raise ValueError("Provide effective_area by band and an exposure together.")
    return {key: _positive(area, "cm^2", "effective_area") for key, area in effective_area.items()}, _positive(
        exposure, "s", "exposure"
    )


def xray_observation(
    result: Mapping[str, Any],
    geometry: Mapping[str, Any],
    *,
    aperture: Any = None,
    center: Any = (0.0, 0.0),
    effective_area: Any = None,
    exposure: Any = None,
) -> dict[str, Any]:
    """Observe an existing XRayBands result at the same band-selection redshift.

    The energy and photon fluxes use 1/(4 pi DL²) and (1+z)/(4 pi DL²).
    Pixel brightness is per arcsec² in the small-angle approximation.
    An optional circular aperture uses physical kpc and includes pixel
    centers on the boundary, without extrapolation outside the map.
    Supplying effective area by band (cm²) and exposure (s) predicts mean
    counts assuming constant throughput in each band. No energy redistribution,
    attenuation, point spread function or stochastic noise is applied.
    """
    distances = _observing_distances(geometry)
    z = distances["redshift"]
    if not np.isclose(result["redshift"], z, atol=1e-12, rtol=1e-10):
        raise ValueError("Geometry redshift must match the XRayBands table redshift.")
    areas, time = _response(effective_area, exposure)
    if areas is not None and areas.keys() != result["bands"].keys():
        raise ValueError("Provide effective_area for each supplied band.")
    out = _footprint(result, distances["angular_diameter_distance"], aperture, center)
    bands = {}
    for name, band in result["bands"].items():
        item = _fluxes(band, out, distances["luminosity_distance"], z)
        if areas is not None and time is not None:
            item["expected_counts"] = SimArray(np.asarray(item["photon_flux"]) * areas[name] * time, "1")
            item["effective_area"] = SimArray(areas[name], "cm^2")
            item["exposure"] = SimArray(time, "s")
        bands[name] = item
    out.update(observation_geometry(z, luminosity_distance=distances["luminosity_distance"]))
    out["bands"] = bands
    return out


@PostprocessorBase.dataclass
class XRayObservation(PostprocessorBase[dict[str, Any]]):
    """Apply xray_observation to a scalar or mapped XRayBands source."""

    signature_name = "pynbodyext.properties.XRayObservation"
    geometry: Mapping[str, Any]
    aperture: Any = None
    center: Any = (0.0, 0.0)
    effective_area: Any = None
    exposure: Any = None

    def __post_init__(self) -> None:
        self.geometry = _observing_distances(self.geometry)
        self.center = tuple(_array(self.center, "center", "kpc").tolist())
        if self.aperture is not None:
            self.aperture = _positive(self.aperture, "kpc", "aperture")
        self.effective_area, self.exposure = _response(self.effective_area, self.exposure)
        for name in ("geometry", "center", "aperture", "effective_area", "exposure"):
            record_init_value(self, name, getattr(self, name))

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return xray_observation(
            value,
            self.geometry,
            aperture=self.aperture,
            center=self.center,
            effective_area=self.effective_area,
            exposure=self.exposure,
        )
