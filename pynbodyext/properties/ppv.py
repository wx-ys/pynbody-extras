"""Velocity-resolved projections and operations on detached spectral cubes."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.special import ndtr

from pynbodyext.calculate import BinAxis, BinNDResult, BoundPost, CalcRuntime, CalculatorBase, Param, Post, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import scalar_weights
from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

from ._gas import freeze_axis, gas_scalar, gas_volume

__all__ = ["PPVSpectrum", "PositionVelocity", "PPVCube", "position_velocity", "ppv_spectrum", "write_ppv"]

_SPEED = "km s^-1"


def _resolve_sequence(runtime: CalcRuntime, values: dict[str, Any], name: str, unit: str) -> None:
    if isinstance(values[name], (list, tuple)):
        resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
        values[name] = [resolve_value_for(resolver, edge, target_units=unit) for edge in values[name]]


def _velocity_edges(values: Any) -> np.ndarray:
    edges = _boundaries(values, "velocity_edges")
    if len(edges) < 2:
        raise ValueError("Supply at least two velocity_edges.")
    return edges


def _line_widths(sim: SimSnap, params: Any, thermal: bool) -> np.ndarray:
    sigma = _scalar(params.instrumental_sigma, _SPEED, "instrumental_sigma")
    if sigma < 0:
        raise ValueError("instrumental_sigma must be nonnegative.")
    if not thermal:
        return np.broadcast_to(sigma, (len(sim),))
    mass = _scalar(params.atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    temperature = gas_scalar(sim, params.temperature_field, "K", readonly=True)
    thermal_variance = units.k.in_units("g km^2 s^-2 K^-1") * temperature / mass
    if not np.isfinite(thermal_variance).all():
        raise ValueError("Thermal variances must be finite.")
    return np.hypot(sigma, np.sqrt(thermal_variance))


def _native_broadener() -> Callable[..., np.ndarray] | None:
    """Older binaries and source-only installations retain the SciPy path."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    if hasattr(_native, "ppv_broaden_columns"):
        return _native.ppv_broaden_columns
    legacy = getattr(_native, "ppv_broaden", None)
    if legacy is None:
        return None

    def promote(edges: np.ndarray, v: np.ndarray, sigma: np.ndarray, w: np.ndarray, *args: Any) -> np.ndarray:
        return legacy(edges, np.asarray(v, dtype=float), sigma, np.asarray(w, dtype=float), *args)

    return promote


def _spectral_sum(
    edges: np.ndarray, velocity: np.ndarray, sigma: np.ndarray, weights: np.ndarray, pixels: np.ndarray, size: int
) -> np.ndarray:
    """Integrate each particle's line over each channel, keeping finite-window losses."""
    broaden = _native_broadener()
    if (
        broaden is not None
        and pixels.dtype == np.intp
        and pixels.flags.aligned
        and all(array.dtype == np.float64 and array.flags.aligned for array in (edges, sigma))
        and all(array.dtype in (np.float32, np.float64) and array.flags.aligned for array in (velocity, weights))
    ):
        return broaden(edges, velocity, sigma, weights, pixels, size, ndtr)
    return _spectral_sum_python(
        edges, np.asarray(velocity, dtype=float), sigma, np.asarray(weights, dtype=float), pixels, size
    )


def _spectral_sum_python(
    edges: np.ndarray, velocity: np.ndarray, sigma: np.ndarray, weights: np.ndarray, pixels: np.ndarray, size: int
) -> np.ndarray:
    axis = BinAxis("velocity", "velocity", edges[:-1], edges[1:])
    out = np.zeros((size, axis.nbins))
    inside_grid = pixels >= 0
    sharp = np.flatnonzero(inside_grid & (sigma == 0))
    if sharp.size:
        channel, inside = axis.assign(velocity[sharp])
        index = sharp[inside]
        np.add.at(out, (pixels[index], channel[inside]), weights[index])
    broad = np.flatnonzero(inside_grid & (sigma > 0))
    # Keep temporary CDF arrays bounded even for a large particle selection.
    step = max(1, 262144 // len(edges))
    for start in range(0, len(broad), step):
        index = broad[start : start + step]
        offset = (edges - velocity[index, None]) / sigma[index, None]
        lo, hi = offset[:, :-1], offset[:, 1:]
        # Integrate the upper tail using the reflected CDF to avoid cancellation near 1.
        sign = np.where(lo > 0, -1.0, 1.0)
        fraction = sign * (ndtr(sign * hi) - ndtr(sign * lo))
        np.add.at(out, pixels[index], weights[index, None] * fraction)
    if not np.isfinite(out).all():
        raise ValueError("Channel sums must be finite.")
    return out


@PropertyBase.dataclass
class PPVCube(PropertyBase[dict[str, Any]]):
    """Deposit an optically thin line onto Cartesian pixels and velocity channels.

    Select particles with positions and velocities in a common frame. The example
    uses unit solar masses.

    Parameters
    ----------
    bins : BinND
        Two Cartesian axes perpendicular to the line of sight.
    velocity_edges : sequence
        Increasing channel boundaries, bare in km/s.
    weight_field : str, default "mass"
        Extensive particle weight to deposit.
    emissivity_field : str, optional
        Volume emissivity in erg/s/cm³ for luminosity weights.
    systemic_velocity : velocity, default 0
        Recession velocity to subtract, bare in km/s.
    instrumental_sigma : velocity, default 0
        Gaussian instrumental standard deviation in km/s.
    atomic_mass : mass, optional
        Particle mass for thermal broadening, bare in g.
    temperature_field : str, default "temp"
        Particle temperatures in K.

    Returns
    -------
    dict
        .run(sim).value contains cube with one weight per (x, y, velocity) bin,
        spatial and velocity edges and line-of-sight geometry.

    See Also
    --------
    ppv_spectrum : Sum over selected pixels without rebinning velocities.

    Notes
    -----
    Use two Cartesian Bin1D axes in bins. The remaining positive coordinate
    gives the receding velocity, after subtracting systemic_velocity. All
    numeric velocities use km/s. Set weight_field to an extensive quantity
    per particle (default mass), or supply volume emissivity in erg/s/cm³
    with emissivity_field. Particle centres select pixels.

    Supply atomic_mass in g (e.g. "16 m_p") for a Gaussian thermal width
    sqrt(kT/m), combined in quadrature with instrumental_sigma. The cube
    contains integrated weights per channel in (nx, ny, nv) order. Finite
    velocity windows omit exterior flux. Zero-width lines use half-open
    channels with the last right boundary included.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PPVCube
    >>> data = PPVCube(sky, [-20, 0, 20])(gas)
    >>> np.testing.assert_allclose(data["cube"].sum(axis=(0, 1)), [1, 1])
    """

    signature_name = "pynbodyext.properties.PPVCube"

    bins: Param[BinNDResult]
    velocity_edges: Param[Any] = Param(target_units=_SPEED)
    weight_field: str = Param.static(default="mass", kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)
    systemic_velocity: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    instrumental_sigma: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "velocity_edges")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to PPVCube or its Pipeline instead of bins.")
        if self.emissivity_field is not None and self.weight_field != "mass":
            raise ValueError("Choose a custom weight_field or emissivity_field.")
        for field in (self.weight_field, self.emissivity_field, self.temperature_field):
            if field is not None and (not isinstance(field, str) or not field.strip()):
                raise ValueError("Spectral field names must be nonempty strings.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual line-of-sight velocity channel boundaries in km/s."""
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "velocity_edges", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Deposit particle weights in sky pixels and velocity channels with optional line broadening."""
        edges = _velocity_edges(params.velocity_edges)
        systemic = _scalar(params.systemic_velocity, _SPEED, "systemic_velocity")
        widths = _line_widths(sim, params, params.atomic_mass is not None)
        data, group = _grid(sim, params.bins)
        velocity = gas_scalar(sim, "v" + data["los_axis"], _SPEED, signed=True, readonly=True, borrow_single=True)
        if systemic != 0:
            velocity = np.subtract(velocity, systemic, dtype=float)
        if params.emissivity_field is not None:
            weights = gas_volume(sim)
            weights *= gas_scalar(sim, params.emissivity_field, "erg cm^-3 s^-1", readonly=True)
            unit = "erg s^-1"
        else:
            weights, unit = scalar_weights(sim, params.weight_field, readonly=True, borrow_single=True)
        spectra = _spectral_sum(edges, velocity, widths, weights, group, params.bins.nbins)
        data.update(
            cube=SimArray(spectra.reshape(*params.bins.shape_bins, -1), unit, copy=False),
            velocity_edges=SimArray(edges, _SPEED),
            systemic_velocity=SimArray(systemic, _SPEED),
            instrumental_sigma=SimArray(params.instrumental_sigma, _SPEED),
            weight_field=params.emissivity_field or params.weight_field,
        )
        if params.atomic_mass is not None:
            data["atomic_mass"] = SimArray(params.atomic_mass, "g")
            data["temperature_field"] = params.temperature_field
        return data

    def spectrum(self, mask: np.ndarray | None = None) -> BoundPost[SimArray]:
        """Sum channel integrals across the selected spatial pixels.

        Notes
        -----
        Bind a PPVSpectrum to this calculator. A boolean mask follows
        (nx, ny) bin order. The result retains the integrated weight per
        velocity channel. For a measured mapping use ppv_spectrum instead.

        Examples
        --------
        Given a PPVCube plan, a spatial mask and gas in its velocity frame.

        >>> spectrum = plan.spectrum(mask=mask)
        >>> assert spectrum(gas).ndim == 1
        """
        return PPVSpectrum(mask)(self)

    def position_velocity(self, axis: str | None = None, mask: np.ndarray | None = None) -> BoundPost[SimArray]:
        """Keep one named spatial axis and all velocity channels.

        Notes
        -----
        Bind PositionVelocity without evaluating the cube. True pixels of
        an (nx, ny) mask contribute their channel integrals. Sum the other
        spatial axis, keeping (n_position, n_velocity) in the weight units.
        The default keeps the first axis. Use position_velocity on saved data.

        Examples
        --------
        Given an xy PPVCube plan with four channels, gas and a boolean mask.

        >>> slit = plan.position_velocity(axis="y", mask=mask)
        >>> assert slit(gas).shape == (mask.shape[1], 4)
        """
        return PositionVelocity(axis, mask)(self)


def _collapse(result: Mapping[str, Any], mask: np.ndarray | None, axis: int | tuple[int, int]) -> SimArray:
    cube = result["cube"]
    if mask is None:
        return cube.sum(axis=axis)
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != cube.shape[:2]:
        raise ValueError("mask must be boolean and match the first two dimensions of the cube.")
    return SimArray(np.sum(np.asarray(cube), axis=axis, where=mask[..., None]), cube.units)


def ppv_spectrum(result: Mapping[str, Any], mask: np.ndarray | None = None) -> SimArray:
    """Sum per-channel weights in the whole image or in pixels where mask is True.

    Parameters
    ----------
    result : mapping
        PPVCube output with per-channel integrals.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        One weight per velocity channel, in the cube weight units.

    See Also
    --------
    PPVSpectrum : Configure a reusable cube reduction.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ppv_spectrum, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = ppv_spectrum(cube)
    >>> np.testing.assert_allclose(data, [1, 1])
    """
    return _collapse(result, mask, (0, 1))


def position_velocity(result: Mapping[str, Any], axis: str | None = None, mask: np.ndarray | None = None) -> SimArray:
    """Keep the named spatial axis (default first) and velocity inside an optional slit mask.

    Parameters
    ----------
    result : mapping
        PPVCube output with per-channel integrals.
    axis : str, optional
        Spatial axis to retain, defaulting to the first.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        Array of shape (n_position, n_velocity), in the cube weight units.

    See Also
    --------
    PositionVelocity : Configure a reusable cube reduction.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import position_velocity, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = position_velocity(cube)
    >>> np.testing.assert_allclose(data, np.eye(2))
    """
    if axis is None:
        axis = result["x_axis"]
    if axis not in (result["x_axis"], result["y_axis"]):
        raise ValueError("axis must name a spatial coordinate in the projection.")
    return _collapse(result, mask, 1 if axis == result["x_axis"] else 0)


@dataclass(frozen=True)
class PPVSpectrum(Post[dict[str, Any], SimArray], name="ppv_spectrum"):
    """Sum PPV weights along both spatial axes.

    Parameters
    ----------
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        The process(cube) method returns one weight per velocity channel, in the
        cube weight units.

    See Also
    --------
    ppv_spectrum : Collapse an existing result directly.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PPVSpectrum, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = PPVSpectrum().process(cube)
    >>> np.testing.assert_allclose(data, [1, 1])
    """

    mask: np.ndarray | None = None

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Sum both spatial dimensions of the optionally masked cube to obtain one weight per channel."""
        return ppv_spectrum(value, self.mask)


@dataclass(frozen=True)
class PositionVelocity(Post[dict[str, Any], SimArray], name="position_velocity"):
    """Collapse a measured PPV cube along one spatial direction.

    Parameters
    ----------
    axis : str, optional
        Spatial axis to retain, defaulting to the first.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        The process(cube) method returns an array of shape (n_position, n_velocity),
        in the cube weight units.

    See Also
    --------
    position_velocity : Collapse an existing result directly.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PositionVelocity, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = PositionVelocity().process(cube)
    >>> np.testing.assert_allclose(data, np.eye(2))
    """

    axis: str | None = None
    mask: np.ndarray | None = None

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Retain one sky axis and velocity by summing the cube over the other spatial axis."""
        return position_velocity(value, self.axis, self.mask)


def write_ppv(result: Mapping[str, Any], path: str | PathLike[str]) -> None:
    """Write a PPV cube with physical edges and units to a new HDF5 file.

    Parameters
    ----------
    result : mapping
        Measured PPVCube containing channel weights and coordinate edges.
    path : path-like
        New local HDF5 destination. An existing path raises FileExistsError.

    Returns
    -------
    None
        The datasets and attributes are written to disk.

    See Also
    --------
    ppv_spectrum : Collapse channels over the aperture before export.

    Notes
    -----
    Store channel integrals in spatial bin order with velocity last. The export
    preserves the original cube weights without converting to density per unit
    velocity.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc. Use an
    empty temporary directory tmp_path.

    >>> import numpy as np
    >>> from pynbodyext.properties import write_ppv, PPVCube
    >>> import h5py
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> path = tmp_path / "example-ppv.h5"
    >>> write_ppv(cube, path)
    >>> with h5py.File(path) as f:
    ...     np.testing.assert_array_equal(f["velocity_edges"], [-20, 0, 20])
    ...     np.testing.assert_array_equal(f["cube"], cube["cube"])
    """
    import h5py

    with h5py.File(path, "x") as file:
        for key, value in result.items():
            if isinstance(value, str):
                file.attrs[key] = value
            else:
                dataset = file.create_dataset(key, data=np.asarray(value))
                dataset.attrs["units"] = str(value.units)
