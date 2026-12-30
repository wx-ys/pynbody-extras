"""Detector geometry, physical units and observables derived after orbit superposition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import kinematics
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.orbit_units import SPEED, physical
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import Camera

from .storage import OrbitStorage, signature

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbodyext.calculate.bins.observations import Observation


def _boundaries(data: Any, unit: str) -> SimArray:
    axis = SampleAxis(physical(data, unit, "edges"))
    return SimArray(axis.edges.copy(), unit)


def intrinsic_geometry(grid: Any, moments: bool) -> dict[str, Any]:
    """Read fixed Cartesian bin definitions, respecting units and final-edge conventions."""
    from pynbodyext.calculate.bins.nodes import BinND

    if isinstance(grid, BinND):
        if not grid.scope.is_empty:
            raise ValueError("Use unscoped Cartesian bins in the figure axes.")
        axes = grid.axes_specs
        if len(axes) != 3 or any(
            not isinstance(a.prop, str) or a.prop != key for a, key in zip(axes, "xyz", strict=True)
        ):
            raise ValueError("Use three fixed bin axes in x, y, z order.")
        if any(a.edges is None or a.out_of_range != "drop" for a in axes):
            raise ValueError("Specify fixed edges and drop outside samples on all axes.")
        edges = tuple(
            SimArray(a.edges, a.units) if a.units is not None and not units.has_unit(a.edges) else a.edges for a in axes
        )
        closed = tuple(a.include_rightmost for a in axes)
    else:
        edges = tuple(grid)
        if len(edges) != 3:
            raise ValueError("Supply three Cartesian edge arrays or fixed x, y, z bins.")
        closed = (True,) * 3
    axes_kpc = tuple(_boundaries(edge, "kpc") for edge in edges)
    dx, dy, dz = (np.diff(np.asarray(e)) for e in axes_kpc)
    volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    return {
        "shape": volume.shape,
        "edges": axes_kpc,
        "closed": closed,
        "cell_size": SimArray(volume, "kpc^3"),
        "camera": None,
        "psf": None,
        "velocity_edges": None,
        "moments": moments,
    }


def projected_geometry(
    camera: Camera, velocity_edges: Any, psf: Any, systemic_velocity: Any, moments: bool
) -> dict[str, Any]:
    """Use the camera's exact slab, basis, pixel order, and signed line of sight."""
    if not isinstance(camera, Camera) or camera.projection != "orthographic":
        raise ValueError("Use an orthographic Camera in the figure frame.")
    edges = None if velocity_edges is None else _boundaries(velocity_edges, SPEED)
    nx, ny = camera.resolution
    area = np.prod([np.ptp(np.asarray(e)) for e in camera.edges]) / (nx * ny)
    return {
        "shape": (ny, nx),
        "edges": camera.edges,
        "camera": camera.to_dict(),
        "velocity_edges": edges,
        "systemic_velocity": scalar_in_units(systemic_velocity, SPEED, "systemic_velocity"),
        "cell_size": SimArray(np.full((ny, nx), area), "kpc^2"),
        "moments": moments,
        "psf": None if psf is None else kinematics.kinematic_psf(psf),
    }


_VARIANCE_FLOOR = 64 * np.finfo(float).eps


def photometry(n: int, mass_to_light: Any, light_unit: str) -> tuple[str, str, np.ndarray]:
    """Keep one mass solution and an explicit, per-orbit conversion for each light band."""
    if mass_to_light is None:
        if light_unit != "1":
            raise ValueError("Specify mass_to_light when using a luminosity unit.")
        return "mass", "Msol", np.ones(n)
    if not isinstance(light_unit, str) or not light_unit.strip():
        raise ValueError("light_unit must specify one linear brightness unit.")
    if light_unit != "1":
        units.Unit(light_unit).ratio("W")
    ratio = physical(mass_to_light, units.Unit("Msol") / units.Unit(light_unit), "mass_to_light")
    if ratio.shape not in ((), (n,)) or np.any(ratio <= 0) or not np.isfinite(1 / ratio).all():
        raise ValueError("Supply positive finite mass_to_light, scalar or one per orbit.")
    return "luminosity", light_unit, np.broadcast_to(ratio, (n,)).copy()


def signal_unit(field: str, quantity: str) -> Any:
    """Units of one extensive row after multiplying by masses in solar units."""
    unit = units.Unit(quantity)
    if field in ("brightness", "density"):
        return unit / units.Unit("kpc") ** (2 if field == "brightness" else 3)
    if field == "Fage":
        return unit * units.Unit("Gyr")
    if field.startswith("Fv"):
        return unit * units.Unit(SPEED) ** (2 if field.endswith("2") or field.count("v") == 2 else 1)
    return unit


def field_shape(field: str, geometry: Mapping[str, Any]) -> tuple[int, ...]:
    """Velocity increases on the last, fastest axis of a histogram."""
    shape = tuple(geometry["shape"])
    return (*shape, len(geometry["velocity_edges"]) - 1) if field == "losvd" else shape


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, where=b > 0, out=np.full_like(a, np.nan, dtype=float))


class OrbitMaps(OrbitStorage, Measurement):
    """Extensive fields and derived moments for a prediction or an independent target.

    Notes
    -----
    Intrinsic arrays are indexed by x, y, z. Images use row y, column x.
    The final LOSVD dimension is a velocity bin, integrated over its width.
    A dark cell has zero extensive signal and undefined intensive quantities.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts, build_library
    >>> from pynbodyext.properties import fit_potential
    >>> field = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    >>> lib = build_library(field, orbit_starts([1, 0, 0], [0, 40, 0]), dt=0.1, steps=20)
    >>> from pynbodyext import viz
    >>> sky = lib.project(viz.Camera([0, 0, 0], [0, 0, 1], 4, 4, 8))
    >>> prediction = sky.predict([2.0])
    >>> assert prediction.observation().image("brightness").shape == (8, 8)
    """

    def check_alignment(self, geometry: Mapping[str, Any], weighting: str, frame: Mapping[str, Any]) -> None:
        """Require the same cells, detector response, velocity frame and choice of tracer."""
        if signature(self["geometry"], self["weighting"], self["frame"]) != signature(geometry, weighting, frame):
            raise ValueError("Target geometry, frame or weighting differs from the contribution matrix.")

    def difference(self, target: OrbitMaps, *fields: str) -> OrbitMaps:
        """Save model minus target in the model units, preserving undefined cells.

        Include common fields by default. For a residual in the actual fit
        mask or a whitened residual use the WeightFit record instead.
        """
        target.check_alignment(self["geometry"], self["weighting"], self["frame"])
        names = fields or tuple(k for k, v in self.items() if isinstance(v, SimArray) and k in target)
        result = OrbitMaps(
            geometry=self["geometry"],
            weighting=self["weighting"],
            weight_unit=self["weight_unit"],
            frame=self["frame"],
            kind="residual",
        )
        for key in names:
            if not isinstance(self.get(key), SimArray) or not isinstance(target.get(key), SimArray):
                raise ValueError(f"No common scalar or histogram field {key!r}.")
            value = self[key]
            observed = target[key].in_units(value.units)
            result[key] = SimArray(np.asarray(value) - np.asarray(observed), value.units)
        result["images"] = tuple(k for k in names if k in self["images"])
        return result

    def observation(self, *fields: str) -> Observation:
        """Expose selected projected images on their original camera for viz.panels."""
        from pynbodyext.calculate.bins.observations import Observation
        from pynbodyext.imaging.image import ImageData

        geometry = self["geometry"]
        if geometry["camera"] is None:
            raise ValueError("Only projected maps have a detector.")
        images = {}
        for key in fields or self["images"]:
            if key not in self["images"]:
                raise ValueError(f"No scalar detector field {key!r}.")
            value = self[key]
            x, y = geometry["edges"]
            images[key] = ImageData(
                np.asarray(value), x_edges=x, y_edges=y, units=value.units, label=key, x_label="u", y_label="v"
            )
        return Observation(
            images=images,
            projections=tuple((k, "measured", k, None) for k in images),
            geometry="orbit",
            camera=geometry["camera"],
            bands=None,
            transfer=None,
            coverage=None,
            transmittance=None,
            weight=self["weighting"],
            frame=self["frame"],
            psf=geometry["psf"],
            systemic_velocity=geometry["systemic_velocity"],
        )

    def kinematics(self, apertures: Any = (), *, axis_ratio: float = 1.0, pa_deg: float = 0.0) -> dict[str, Any]:
        """Recompute the standard projected aperture diagnostics in the (x, y) bin convention."""
        geom = self["geometry"]
        if self.get("kind") == "residual" or geom["camera"] is None or "velocity" not in self:
            raise ValueError("Use a projection with velocity moments.")
        kinematics.validate_options("mass", None, axis_ratio, pa_deg)
        data = {k: self[k].T for k in ("velocity", "dispersion", "v_rms")}
        x, y = geom["edges"]
        data.update(weight=self["F"].T, x_edges=x, y_edges=y, pixel_area=geom["cell_size"].T)
        result = kinematics.project(data, kinematics.aperture_radii(apertures), axis_ratio, pa_deg)
        # The summed random energy must also clear the numerical floor
        # set by the summed streaming energy, even with some warm pixels.
        ratio = result["apertures"]["v_over_sigma"]
        ratio[ratio >= 1 / np.sqrt(_VARIANCE_FLOOR)] = np.nan
        return result


def maps(
    raw: dict[str, np.ndarray],
    geometry: dict[str, Any],
    weighting: str,
    unit: str,
    frame: dict[str, Any],
    budget: dict[str, float],
) -> OrbitMaps:
    """Form ratios only after combining all orbit and PSF components."""
    projected = geometry["camera"] is not None
    flux = raw["F"].reshape(geometry["shape"])
    result = OrbitMaps(geometry=geometry, weighting=weighting, weight_unit=unit, frame=frame, budget=budget)
    for key, values in raw.items():
        result[key] = SimArray(values.reshape(field_shape(key, geometry)), signal_unit(key, unit))
    density = "brightness" if projected else "density"
    result[density] = SimArray(flux / np.asarray(geometry["cell_size"]), signal_unit(density, unit))
    for tag in ("age", "metallicity"):
        if "F" + tag in raw:
            result[tag] = SimArray(_ratio(raw["F" + tag].reshape(flux.shape), flux), "Gyr" if tag == "age" else "1")
    if geometry["moments"]:
        suffixes = [""] if projected else list("xyz")
        for suffix in suffixes:
            name = "Fv" + suffix
            mean = _ratio(raw[name].reshape(flux.shape), flux)
            second = _ratio(raw[name + "2"].reshape(flux.shape), flux)
            var = second - mean**2
            # A very cold component below the floating point floor is unresolved.
            tolerance = _VARIANCE_FLOOR * np.maximum(second, mean**2)
            # Treat both signs of cancellation alike. Preserve missing cells
            # and materially negative residuals as undefined.
            sigma = np.sqrt(np.where(np.abs(var) <= tolerance, 0.0, np.where(var > 0, var, np.nan)))
            key = "_" + suffix if suffix else ""
            result["velocity" + key] = SimArray(mean, SPEED)
            result["dispersion" + key] = SimArray(sigma, SPEED)
            result["dispersion_resolved" + key] = var > tolerance
            result["v_rms" + key] = SimArray(np.sqrt(second), SPEED)
            if projected:
                result["v_over_sigma"] = SimArray(_ratio(mean, np.where(var > tolerance, sigma, np.nan)), "1")
        if not projected:
            for pair in ("xy", "xz", "yz"):
                a, b = pair[0], pair[1]
                cross = _ratio(raw["Fv" + a + "v" + b].reshape(flux.shape), flux)
                cov = cross - np.asarray(result["velocity_" + a]) * np.asarray(result["velocity_" + b])
                result["covariance_" + pair] = SimArray(cov, units.Unit(SPEED) ** 2)
    result["images"] = tuple(k for k, v in result.items() if isinstance(v, SimArray) and v.ndim == 2)
    return result
