"""Finite straight sightlines with kernel-weighted gas columns."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate import CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.bins._measurements._gas_maps import _nuclei
from pynbodyext.properties._axes import _resolve_sequence, freeze_axis
from pynbodyext.properties._gas import gas_scalar, gas_volume
from pynbodyext.properties.gas.magnetism import _GAUSS, _vector
from pynbodyext.properties.gas.species import check_gas_input
from pynbodyext.util.arrays import scalar_in_units as _scalar

from .ppv import _SPEED, _line_widths, _spectral_sum, _velocity_edges

__all__ = ["Sightline"]

_PC_CM = units.pc.in_units("cm")


def _integrate(impact: np.ndarray, lo: np.ndarray, hi: np.ndarray, smooth: np.ndarray) -> np.ndarray:
    """Integrate the normalized cubic spline on clipped chords in units of h."""
    kernel = CubicSplineKernel()
    nodes, weights = np.polynomial.legendre.leggauss(20)
    result = np.zeros_like(impact)
    # Split at closest approach and each spline break. A single full-line
    # projected kernel would overcount particles near the ray endpoints.
    for start in range(0, len(impact), 4096):
        chunk = slice(start, start + 4096)
        b, left, right = impact[chunk], lo[chunk], hi[chunk]
        transition = np.sqrt(np.maximum(0, 1 - b**2))
        for bound in (-transition, 0.0, transition, right):
            end = np.clip(bound, left, right)
            half = (end - left) * 0.5
            keep = half > 0
            if np.any(keep):
                x = left[keep, None] + half[keep, None] * (nodes + 1)
                radii = np.hypot(b[keep, None], x)
                result[chunk][keep] += half[keep] * (kernel.value(radii, 1.0) @ weights)
            left = end
    return result / smooth**2


def _chords(sim: SimSnap, params: Any) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    start, end = (np.asarray(point, dtype=float) for point in (params.start, params.end))
    if any(point.shape != (3,) or not np.isfinite(point).all() for point in (start, end)):
        raise ValueError("start and end must be finite three-vectors.")
    length = np.linalg.norm(end - start)
    if not np.isfinite(length) or length == 0:
        raise ValueError("A sightline requires distinct endpoints at finite separation.")
    direction = (end - start) / length
    pos = _vector(sim, "pos", "kpc") - start
    smooth = gas_scalar(sim, params.smooth_field, "kpc", positive=True)
    distance = pos @ direction
    impact = np.linalg.norm(pos - distance[:, None] * direction, axis=1)
    b = impact / smooth
    extent = np.sqrt(np.maximum(0, 4 - b**2))
    lo = np.maximum(-distance / smooth, -extent)
    hi = np.minimum((length - distance) / smooth, extent)
    index = np.flatnonzero(lo < hi)
    index = index[np.argsort(distance[index], kind="stable")]
    kernel = _integrate(b[index], lo[index], hi[index], smooth[index] * 1000)
    volume = gas_volume(sim)[index]
    path = volume / _PC_CM**3 * kernel
    if not np.isfinite(path).all():
        raise ValueError("Effective path lengths must be finite.")
    data = {
        "start": SimArray(start, "kpc"),
        "end": SimArray(end, "kpc"),
        "length": SimArray(length, "kpc"),
        "index": index,
        "distance": SimArray(distance[index], "kpc"),
        "impact_parameter": SimArray(impact[index], "kpc"),
        "path_length": SimArray(path, "pc"),
    }
    return data, direction, index, kernel / _PC_CM**2


@PropertyBase.dataclass
class Sightline(PropertyBase[dict[str, Any]]):
    """Integrate a directed segment from start to end in the active gas frame.

    Parameters
    ----------
    start, end : array-like
        Directed xyz endpoints, bare in kpc.
    number_field : str or field, optional
        Physical species number density in cm^-3.
    element_field : str, optional
        Element mass fraction as an alternative to number_field.
    atomic_mass : mass, optional
        Mass of one atom, bare in g, required for converting mass to number.
    ion_fraction_field : str, optional
        Fraction of the selected element in the target ionization state.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    velocity_edges : sequence, optional
        Channel boundaries in km/s for species columns.
    thermal_broadening : bool, default False
        Use the particle temperature and atomic mass for Gaussian widths.
    temperature_field : str, default "temp"
        Particle temperatures in K.
    instrumental_sigma : velocity, default 0
        Gaussian channel broadening in km/s.
    electron_field : str or field, optional
        Physical electron number density in cm^-3.
    magnetic_field : str, optional
        Vector field for Faraday rotation with electron weighting.
    magnetic_unit : unit, optional
        Explicit magnetic unit used for conversion.

    Returns
    -------
    dict
        .run(sim).value contains index and effective path_length (pc) per
        intersected kernel, with optional column_density (cm^-2), velocity_column
        and electron diagnostics.

    See Also
    --------
    voigt_spectrum : Resolve individual components with intrinsic line profiles.

    Notes
    -----
    Numeric coordinates are physical kpc. Supply smooth=h for Pynbody's
    cubic spline with support radius 2h, mass and rho. Unwrap periodic
    boundaries first. index refers to the filtered input. distance orders
    particle centres along the ray, including centres outside the segment
    whose kernels overlap it. path_length is V times the clipped integral
    of W, an effective path contribution, not a tiling of the segment.

    Use number_field (cm^-3) or element_field (mass fraction) with atomic_mass
    (g) and optional ion_fraction_field. A species measurement also reads
    vel and returns the projected velocities. The cm^-2 column_density
    includes all velocities. Supply velocity_edges (km/s) for velocity_column, a
    per-channel column, not optical depth. Positive velocity points to end.
    Enable thermal_broadening with atomic_mass to add Gaussian thermal widths.

    Both number_field and electron_field accept a name or GasSpecies.field.
    Supply electron_field (cm^-3) for dispersion_measure and magnetic_field
    for rotation_measure. Magnetic units follow MagneticDiagnostics. Positive
    rotation denotes a field pointing to end. No cosmological redshift factors,
    background ionization model or radiation transfer are applied.

    Examples
    --------
    For gas with h = 0.4 kpc at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc, the +z
    ray intersects only the first particle moving at -10 km/s.

    >>> import numpy as np
    >>> from pynbodyext.properties import Sightline
    >>> ray = Sightline([0.5, 0.5, -1], [0.5, 0.5, 2], "nH")(gas)
    >>> np.testing.assert_allclose(ray["velocity"], [-10])
    """

    signature_name = "pynbodyext.properties.Sightline"

    start: Param[Any] = Param(target_units="kpc")
    end: Param[Any] = Param(target_units="kpc")
    number_field: Param[str | SimArray] | None = Param(default=None)
    smooth_field: str = Param.static(default="smooth", kw_only=True)
    element_field: str | None = Param.static(default=None, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    ion_fraction_field: str | None = Param.static(default=None, kw_only=True)
    velocity_edges: Param[Any] = Param(default=None, target_units=_SPEED, kw_only=True)
    thermal_broadening: bool = Param.static(default=False, kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    instrumental_sigma: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    electron_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    magnetic_field: str | None = Param.static(default=None, kw_only=True)
    magnetic_unit: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.electron_field is not None:
            check_gas_input(self.electron_field, "ne")
        if self.number_field is not None:
            check_gas_input(self.number_field, "number")
        freeze_axis(self, "velocity_edges")
        if self.element_field is not None:
            if self.number_field is not None or self.atomic_mass is None:
                raise ValueError("Choose number_field or an element_field paired with atomic_mass.")
        elif self.ion_fraction_field is not None or (self.atomic_mass is not None and not self.thermal_broadening):
            raise ValueError("Element and ion conversion requires element_field.")
        if self.velocity_edges is not None and self.element_field is None and self.number_field is None:
            raise ValueError("Velocity channels require a species column.")
        if not isinstance(self.thermal_broadening, bool) or (
            self.thermal_broadening and (self.atomic_mass is None or self.velocity_edges is None)
        ):
            raise ValueError("Enable thermal_broadening with velocity_edges and atomic_mass.")
        if self.magnetic_field is not None and self.electron_field is None:
            raise ValueError("Rotation measure requires electron_field.")
        if self.magnetic_unit is not None and self.magnetic_field is None:
            raise ValueError("magnetic_unit requires magnetic_field.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve the segment endpoints in kpc and optional velocity channel edges in km/s."""
        values = super().resolve_params(runtime)
        for name in ("start", "end"):
            _resolve_sequence(runtime, values, name, "kpc")
        _resolve_sequence(runtime, values, "velocity_edges", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Integrate intersected gas kernels along the segment for species columns or electron diagnostics."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring a sightline.")
        result, direction, index, kernel = _chords(sim, params)
        if params.number_field is not None or params.element_field is not None:
            velocity = _vector(sim, "vel", _SPEED)[index] @ direction
            result["velocity"] = SimArray(velocity, _SPEED)
            if params.number_field is not None:
                number = gas_scalar(sim, params.number_field, "cm^-3")[index]
                column = number * np.asarray(result["path_length"]) * _PC_CM
            else:
                column = _nuclei(sim, params)[index] * kernel
            if not np.isfinite(column.sum()):
                raise ValueError("Column density must be finite.")
            result["particle_column"] = SimArray(column, "cm^-2")
            result["column_density"] = SimArray(column.sum(), "cm^-2")
            if params.velocity_edges is not None:
                sigma = _line_widths(sim, params, params.thermal_broadening)[index]
                edges = _velocity_edges(params.velocity_edges)
                profile = _spectral_sum(edges, velocity, sigma, column, np.zeros_like(index), 1)
                result["velocity_edges"] = SimArray(edges, _SPEED)
                result["velocity_column"] = SimArray(profile[0], "cm^-2")
        if params.velocity_edges is None and _scalar(params.instrumental_sigma, _SPEED, "instrumental_sigma") != 0:
            raise ValueError("instrumental_sigma requires velocity_edges.")
        if params.electron_field is not None:
            electron = gas_scalar(sim, params.electron_field, "cm^-3")[index]
            dispersion = electron * np.asarray(result["path_length"])
            result["dispersion_measure"] = SimArray(dispersion.sum(), "pc cm^-3")
            if params.magnetic_field is not None:
                field = _vector(sim, params.magnetic_field, _GAUSS, magnetic_unit=params.magnetic_unit)
                parallel = (field[index] @ direction) * 1e6
                result["rotation_measure"] = SimArray(0.812 * (dispersion @ parallel), "rad m^-2")
        return result
