"""Flat-universe survey paths and flux measurements for a present-day observer."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import (
    Param,  # noqa: F401 - inherited source annotation
    record_init_value,
)
from pynbodyext.kernels.catalogue import column_values
from pynbodyext.kernels.observation import _distance, _positive, source_redshift
from pynbodyext.util._cosmology import _background
from pynbodyext.util.arrays import scalar_in_units as _scalar

__all__ = ["XRayObservation", "absorption_path", "observation_geometry", "survey_volume", "xray_observation"]

_SCALE = units.Mpc.ratio("kpc") / units.rad.ratio("arcsec")


def observation_geometry(
    redshift: float,
    *,
    luminosity_distance: Any = None,
    angular_diameter_distance: Any = None,
    angular_scale: Any = None,
    cosmology: Any = None,
) -> dict[str, Any]:
    """Infer distances from a scale, distance or flat matter plus Lambda cosmology.

    Choose one explicit distance, angular scale or cosmology.

    Parameters
    ----------
    redshift : float
        Nonnegative source redshift relative to the observer.
    luminosity_distance : length, optional
        Explicit luminosity distance in Mpc.
    angular_diameter_distance : length, optional
        Explicit angular diameter distance in Mpc.
    angular_scale : float, optional
        Physical transverse kpc per arcsecond.
    cosmology : mapping or SimSnap, optional
        Flat background specified by h, omegaM0 and omegaL0.

    Returns
    -------
    dict
        Redshift, luminosity and angular diameter distances in Mpc, and angular
        scale in kpc per arcsecond.

    See Also
    --------
    xray_observation : Convert luminosity to flux with this geometry.

    Notes
    -----
    Bare distances are Mpc and angular scale is physical kpc per arcsecond.
    Provide a Pynbody snapshot or a mapping with h, omegaM0 and omegaL0
    for cosmology. At z=0 give an explicit local distance or scale.
    The observer is at zero redshift and DL=(1+z)^2 DA.

    Examples
    --------
    Use a specified angular diameter distance at redshift one.

    >>> import numpy as np
    >>> from pynbodyext.properties import observation_geometry
    >>> geo = observation_geometry(1, angular_diameter_distance=1000)
    >>> np.testing.assert_allclose(geo["luminosity_distance"], 4000)
    """
    z = source_redshift(redshift)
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

    Parameters
    ----------
    z_min, z_max : array-like
        Redshift limits with 0 <= z_min < z_max.
    cosmology : mapping or SimSnap
        Flat background with h, omegaM0 and omegaL0.
    coverage : array-like, default 1
        Fraction between zero and one per sightline.

    Returns
    -------
    dict
        Dimensionless full_delta_x, coverage and observed delta_x.

    See Also
    --------
    column_density_distribution : Normalize counts by observed absorption distance.

    Notes
    -----
    Endpoints and coverage broadcast. Coverage is the observed fraction
    of *absorption distance*. For redshift gaps sum the individual observed
    intervals instead. Pass delta_x to column_density_distribution, masking
    columns without observed path.

    Integrate dX/dz = (1+z)² H₀/H(z) over the redshift interval before scaling by
    coverage.

    Examples
    --------
    Observe half the absorption path over the interval from z=0 to 1.

    >>> import numpy as np
    >>> from pynbodyext.properties import absorption_path
    >>> model = dict(h=0.7, omegaM0=0.3, omegaL0=0.7)
    >>> path = absorption_path(0, 1, cosmology=model, coverage=0.5)
    >>> np.testing.assert_allclose(path["delta_x"], 0.5 * path["full_delta_x"])
    """
    _, m = _background(cosmology)
    a, b, f = np.broadcast_arrays(
        *(
            column_values(x, name, "1", vector=False)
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
    """Comoving volume in Mpc³ for a single shell and a fixed field in sr.

    Parameters
    ----------
    z_min, z_max : float
        Redshift limits with 0 <= z_min < z_max.
    solid_angle : quantity
        Positive field of view up to 4 pi sr, bare in sr.
    cosmology : mapping or SimSnap
        Flat background with h, omegaM0 and omegaL0.

    Returns
    -------
    SimArray
        Comoving shell volume in cubic Mpc.

    See Also
    --------
    observation_geometry : Convert to luminosity and angular distances.

    Notes
    -----
    For comoving radial distances r₁ and r₂ in a flat geometry, the volume is
    solid_angle times (r₂³ - r₁³)/3. No survey completeness correction is applied.

    Examples
    --------
    Compare a footprint of one steradian with the entire sky.

    >>> import numpy as np
    >>> from pynbodyext.properties import survey_volume
    >>> model = dict(h=0.7, omegaM0=0.3, omegaL0=0.7)
    >>> v = survey_volume(0, 1, 1, cosmology=model)
    >>> full = survey_volume(0, 1, 4 * np.pi, cosmology=model)
    >>> np.testing.assert_allclose(full, 4 * np.pi * v)
    """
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
    z = source_redshift(geometry["redshift"])
    dl = _positive(geometry["luminosity_distance"], "Mpc", "luminosity_distance")
    da = _positive(geometry["angular_diameter_distance"], "Mpc", "angular_diameter_distance")
    if not np.isclose(dl, da * (1 + z) ** 2, atol=0, rtol=1e-9):
        raise ValueError("Distances must satisfy distance duality for the selected redshift.")
    return {"redshift": z, "luminosity_distance": dl, "angular_diameter_distance": da}


def _footprint(result: Mapping[str, Any], distance: float, aperture: Any, center: Any) -> dict[str, Any]:
    xy = column_values(center, "center", "kpc")
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Use a finite pair of physical coordinates for center.")
    if "pixel_area" not in result:
        if aperture is not None:
            raise ValueError("An aperture requires an XRayBands map.")
        return {}
    area = column_values(result["pixel_area"], "pixel_area", "kpc^2", vector=False)
    if area.ndim != 2 or not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Require positive finite pixel areas.")
    out = deepcopy({key: result[key] for key in ("x_axis", "y_axis", "los_axis", "x_edges", "y_edges")})
    out["pixel_solid_angle"] = SimArray(area / (distance * _SCALE) ** 2, "arcsec^2")
    if aperture is not None:
        radius = _positive(aperture, "kpc", "aperture")
        axes = []
        for size, field in zip(area.shape, ("x_edges", "y_edges"), strict=True):
            axis = column_values(result[field], field, "kpc")
            if len(axis) != size + 1 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("Supply ordered edges matching the pixel grid.")
            axes.append((axis[1:] + axis[:-1]) * 0.5)
        out["aperture_mask"] = np.hypot(axes[0][:, None] - xy[0], axes[1][None, :] - xy[1]) <= radius
        out["aperture_solid_angle"] = out["pixel_solid_angle"][out["aperture_mask"]].sum()
    return out


def _fluxes(band: Mapping[str, Any], footprint: Mapping[str, Any], dl: float, z: float) -> dict[str, Any]:
    solid_angle = footprint.get("pixel_solid_angle")
    shape = () if solid_angle is None else solid_angle.shape
    result = {"limits_keV": deepcopy(band["limits_keV"])}
    for name, field, unit, factor in (
        ("energy", "luminosity", "erg s^-1", 1),
        ("photon", "photon_luminosity", "s^-1", 1 + z),
    ):
        lum = column_values(band[field], field, unit, vector=False)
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

    Parameters
    ----------
    result : mapping
        Measured luminosities and band metadata from XRayBands.
    geometry : mapping
        Distances from observation_geometry at the band table redshift.
    aperture : length, optional
        Circular aperture radius for mapped observations, bare in kpc.
    center : pair, default (0, 0)
        Physical aperture centre in map coordinates, bare in kpc.
    effective_area : mapping, optional
        Collecting area by band in cm², required with exposure.
    exposure : time, optional
        Integration time in seconds, required with effective_area.

    Returns
    -------
    dict
        Energy flux (erg/s/cm²) and photon flux (1/s/cm²) per band, with optional
        expected_counts and aperture totals.

    See Also
    --------
    XRayObservation : Bind a distance and detector model to a source.

    Notes
    -----
    The energy and photon fluxes use 1/(4 pi DL²) and (1+z)/(4 pi DL²).
    Pixel brightness is per arcsec² in the small-angle approximation.
    The band and geometry redshifts must agree after conversion to
    dimensionless values. The result keeps its own band limits and edges.
    An optional circular aperture uses physical kpc and includes pixel
    centers on the boundary, without extrapolation outside the map.
    Supplying effective area by band (cm²) and exposure (s) predicts mean
    counts assuming constant throughput in each band. No energy redistribution,
    attenuation, point spread function or stochastic noise is applied.

    Examples
    --------
    Use two gas particles of volume 1 kpc³ each at 10^7 K with ne = nH = 1 cm^-3.
    Use synthetic coefficients to check the normalization.

    >>> import numpy as np
    >>> from pynbodyext.properties import xray_observation, XRayBands, xray_band_table, observation_geometry
    >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    >>> src = XRayBands(table, hardness=None)
    >>> geo = observation_geometry(0, luminosity_distance=10)
    >>> out = xray_observation(src(gas), geo, effective_area={"soft": 2}, exposure=3)
    >>> band = out["bands"]["soft"]
    >>> np.testing.assert_allclose(band["expected_counts"], 6 * band["photon_flux"])
    """
    distances = _observing_distances(geometry)
    z = distances["redshift"]
    if not np.isclose(source_redshift(result["redshift"]), z, atol=1e-12, rtol=1e-10):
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
    """Apply xray_observation to a scalar or mapped XRayBands source.

    Parameters
    ----------
    geometry : mapping
        Distances from observation_geometry at the band table redshift.
    aperture : length, optional
        Circular aperture radius for mapped observations, bare in kpc.
    center : pair, default (0, 0)
        Physical aperture centre in map coordinates, bare in kpc.
    effective_area : mapping, optional
        Collecting area by band in cm², required with exposure.
    exposure : time, optional
        Integration time in seconds, required with effective_area.
    source : calculator
        XRayBands measurement returning intrinsic luminosities.

    Returns
    -------
    dict
        .run(sim).value contains energy flux (erg/s/cm²) and photon flux (1/s/cm²)
        per band, with optional expected_counts and aperture totals.

    See Also
    --------
    xray_observation : Observe an existing luminosity result.

    Notes
    -----
    Energy flux is luminosity divided by 4 pi D_L². Multiply the photon luminosity
    by 1+z before applying the same dilution. Expected counts assume constant band
    response without detector noise or absorption. The source and
    geometry must have the same physical redshift. The returned map
    retains independent pixel edges and observed band limits.

    Examples
    --------
    Use two gas particles of volume 1 kpc³ each at 10^7 K with ne = nH = 1 cm^-3.
    Use synthetic coefficients to check the normalization.

    >>> import numpy as np
    >>> from pynbodyext.properties import XRayObservation, XRayBands, xray_band_table, observation_geometry
    >>> table = xray_band_table([1e6, 1e8], [0.5, 1.5], [[1.0], [9.0]], bands={"soft": (0.5, 1.5)})
    >>> src = XRayBands(table, hardness=None)
    >>> geo = observation_geometry(0, luminosity_distance=10)
    >>> obs = XRayObservation(geo, source=src, effective_area={"soft": 2}, exposure=3)
    >>> band = obs(gas)["bands"]["soft"]
    >>> np.testing.assert_allclose(band["expected_counts"], 6 * band["photon_flux"])
    """

    signature_name = "pynbodyext.properties.XRayObservation"
    signature_version = 1
    geometry: Mapping[str, Any]
    aperture: Any = None
    center: Any = (0.0, 0.0)
    effective_area: Any = None
    exposure: Any = None

    def __post_init__(self) -> None:
        self.geometry = _observing_distances(self.geometry)
        self.center = tuple(column_values(self.center, "center", "kpc").tolist())
        if self.aperture is not None:
            self.aperture = _positive(self.aperture, "kpc", "aperture")
        self.effective_area, self.exposure = _response(self.effective_area, self.exposure)
        for name in ("geometry", "center", "aperture", "effective_area", "exposure"):
            record_init_value(self, name, getattr(self, name))

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Convert X-ray band luminosities to observed fluxes and optionally expected photon counts."""
        return xray_observation(
            value,
            self.geometry,
            aperture=self.aperture,
            center=self.center,
            effective_area=self.effective_area,
            exposure=self.exposure,
        )
