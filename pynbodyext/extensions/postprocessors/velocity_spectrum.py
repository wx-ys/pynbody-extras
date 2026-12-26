"""Velocity and density-weighted vector spectra on a periodic Cartesian mesh."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - generated source annotation
from pynbodyext.extensions.postprocessors._spectra import _k_axis
from pynbodyext.kernels.values import _reject_masked
from pynbodyext.products._layout import _XYZ, _layout
from pynbodyext.util.arrays import array_unit_source, scalar_in_units

__all__ = ["DensityVelocitySpectrum", "density_velocity_spectrum", "velocity_spectrum"]

_DENSITY = "Msol kpc^-3"


def _physical_array(value: Any, target: str, *, allow_missing: bool = False) -> np.ndarray:
    if target in ("kpc", "kpc^-1") and isinstance(value, (list, tuple)):
        return np.asarray([scalar_in_units(x, target, "spectral coordinate") for x in value])
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError("The input grid, box and wavenumbers must be real.")
    value = array_unit_source(value)
    context = value.conversion_context() if hasattr(value, "conversion_context") else {}
    scale = value.units.ratio(target, **context) if units.has_unit(value) else 1.0
    array = np.asarray(array, dtype=float) * scale
    if not allow_missing and not np.isfinite(array).all():
        raise ValueError("The input grid, box and wavenumbers must be finite.")
    return array


def _power(coeff: np.ndarray, wave: np.ndarray, nyquist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helmholtz projection of one Fourier plane, averaging aliased signs."""
    k = np.linalg.norm(wave, axis=-1)
    direction = np.divide(wave, k[..., None], out=np.zeros_like(wave), where=k[..., None] > 0)
    # On an even grid the +/- Nyquist waves sample identically. Averaging
    # independent sign choices leaves the diagonal powers of those axes
    # but cancels cross terms with every other axis.
    regular = np.where(nyquist, 0.0, direction)
    aliased = np.where(nyquist, direction**2, 0.0)
    longitudinal = abs(np.sum(regular * coeff, axis=-1)) ** 2 + np.sum(aliased * abs(coeff) ** 2, axis=-1)
    transverse = np.sum(abs(np.cross(regular, coeff)) ** 2, axis=-1)
    transverse += np.sum((np.sum(aliased, axis=-1, keepdims=True) - aliased) * abs(coeff) ** 2, axis=-1)
    return k, longitudinal, transverse


def velocity_spectrum(velocity: Any, box_size: Any, k_edges: Any, *, subtract_mean: bool = True) -> dict[str, Any]:
    """Split periodic velocities into longitudinal and transverse energies.

    Parameters
    ----------
    velocity : array-like
        Periodic cell velocities, shape (nx, ny, nz, 3), bare in km/s.
    box_size : length or triple
        Physical periodic lengths, bare in kpc.
    k_edges : sequence
        Increasing nonnegative angular wavenumber edges in inverse kpc.
    subtract_mean : bool, default True
        Omit the uniform velocity from total_energy.

    Returns
    -------
    dict
        Shell arrays longitudinal_energy and transverse_energy in km²/s², mode
        counts and separate mean, excluded and total energies.

    See Also
    --------
    density_velocity_spectrum : Transform a density-weighted vector field.

    Notes
    -----
    Supply a real (nx, ny, nz, 3) array of uniformly spaced cell velocities
    in km/s, a positive scalar or three physical box lengths in kpc, and
    increasing nonnegative angular wavenumber edges in inverse kpc. SimArray
    inputs may carry equivalent physical units. No interpolation, window,
    density weighting or extrapolation is applied.

    Each shell contains the sum of 0.5 |v_hat|² over its Fourier modes,
    with forward normalization by the cell count. These are energies per
    unit mass in km²/s². Shells include the lower edge and the last shell
    includes its upper edge. Ties allow four float64 epsilons of relative
    roundoff from unit conversion and wavevector norms.
    mode_count includes both conjugates, with each Nyquist mode counted
    once at its own index. nyquist_mode_count counts modes with at least
    one Nyquist coordinate. Their longitudinal and transverse energies
    average over the indistinguishable signs of those coordinates.

    The zero mode has no direction and is always reported separately as
    mean_energy. total_energy includes shell energies and excluded_energy
    (nonzero modes outside the edges), plus mean_energy only if subtract_mean
    is false. Thus it equals half the volume mean squared speed of the
    chosen field, up to transform and summation roundoff.

    Examples
    --------
    For a uniform flow along x, only the zero mode contributes.

    >>> import numpy as np
    >>> from pynbodyext.properties import velocity_spectrum
    >>> v = np.zeros((3, 3, 3, 3))
    >>> v[..., 0] = 2
    >>> result = velocity_spectrum(v, 3, [0, 5])
    >>> np.testing.assert_allclose(result["mean_energy"], 2)
    >>> np.testing.assert_allclose(result["total_energy"], 0, atol=1e-25)
    """
    v = _physical_array(velocity, "km s^-1")
    box = _physical_array(box_size, "kpc")
    edges = _physical_array(k_edges, "kpc^-1")
    _check_grid(v, box)
    return _spectrum(v, box, edges, subtract_mean, units.Unit("km s^-1"))


def _check_grid(v: np.ndarray, box: np.ndarray) -> None:
    if v.ndim != 4 or v.shape[-1] != 3 or min(v.shape[:3]) < 2:
        raise ValueError("velocity requires a grid of shape (nx, ny, nz, 3) with at least two cells per axis.")
    if box.shape not in ((), (3,)) or np.any(box <= 0):
        raise ValueError("box_size requires one or three positive lengths.")


def _spectrum(v: np.ndarray, box: np.ndarray, edges: np.ndarray, subtract_mean: bool, unit: Any) -> dict[str, Any]:
    if edges.ndim != 1 or edges.size < 2 or edges[0] < 0 or np.any(np.diff(edges) <= 0):
        raise ValueError("k_edges requires increasing nonnegative wavenumbers.")
    if not isinstance(subtract_mean, (bool, np.bool_)):
        raise ValueError("subtract_mean must be boolean.")

    # Subtract a common offset first to retain small fluctuations in a
    # rapidly moving frame. The physical input was copied during conversion.
    origin = v[0, 0, 0].copy()
    v -= origin
    offset = v.mean(axis=(0, 1, 2))
    v -= offset
    mean = offset + origin
    bulk = 0.5 * float(mean @ mean)
    coeff = np.fft.rfftn(v, axes=(0, 1, 2), norm="forward")
    shape = np.array(v.shape[:3])
    modes = [np.rint(n * np.fft.fftfreq(n)) for n in shape[:2]]
    modes.append(np.arange(shape[2] // 2 + 1))
    factor = 2 * np.pi / np.broadcast_to(box, (3,))
    # The last transform axis retains only the independent half. The
    # zero and even Nyquist planes already include their conjugates.
    multiplicity = np.full(len(modes[2]), 2, dtype=int)
    multiplicity[0] = 1
    if shape[2] % 2 == 0:
        multiplicity[-1] = 1

    nbin = edges.size - 1
    tolerance = 4 * np.finfo(float).eps
    lower = edges[:-1] * (1 - tolerance)
    upper = edges[-1] * (1 + tolerance)
    count = np.zeros(nbin, dtype=int)
    aliased_count = np.zeros_like(count)
    parallel = np.zeros(nbin)
    perpendicular = np.zeros(nbin)
    excluded = 0.0
    for i, mx in enumerate(modes[0]):
        # One plane at a time bounds temporary vector fields on large meshes.
        indices = np.stack(np.broadcast_arrays(mx, modes[1][:, None], modes[2]), axis=-1)
        aliased = 2 * abs(indices) == shape
        k, longitudinal, transverse = _power(coeff[i], indices * factor, aliased)
        bins = np.searchsorted(lower, k, side="right") - 1
        inside = (k > 0) & (bins >= 0) & (k <= upper)
        group = bins[inside]
        copies = np.broadcast_to(multiplicity, k.shape)[inside]
        count += np.bincount(group, weights=copies, minlength=nbin).astype(int)
        aliased_count += np.bincount(group, weights=copies * aliased.any(axis=-1)[inside], minlength=nbin).astype(int)
        parallel += np.bincount(group, weights=0.5 * copies * longitudinal[inside], minlength=nbin)
        perpendicular += np.bincount(group, weights=0.5 * copies * transverse[inside], minlength=nbin)
        excluded += 0.5 * np.sum(((longitudinal + transverse) * multiplicity)[~inside])

    shell = parallel + perpendicular
    energy = unit**2
    return {
        "k_edges": SimArray(edges, "kpc^-1"),
        "mode_count": count,
        "nyquist_mode_count": aliased_count,
        "energy": SimArray(shell, energy),
        "longitudinal_energy": SimArray(parallel, energy),
        "transverse_energy": SimArray(perpendicular, energy),
        "mean_velocity": SimArray(mean, unit),
        "mean_energy": SimArray(bulk, energy),
        "excluded_energy": SimArray(excluded, energy),
        "total_energy": SimArray(shell.sum() + excluded + (0 if subtract_mean else bulk), energy),
    }


def _reference(v: np.ndarray, rho: np.ndarray, mean: str) -> np.ndarray:
    """Center the owned array in place before multiplying by density."""
    if mean not in ("mass", "volume", "none"):
        raise ValueError("Choose mass, volume or none for mean.")
    vacuum = rho == 0
    if mean != "volume":
        v[vacuum] = 0
    if not np.isfinite(v).all():
        raise ValueError("Provide finite velocities everywhere contributing to the requested mean or spectrum.")
    if mean == "none":
        return np.zeros(3)
    origin = v.reshape(-1, 3)[rho.argmax()].copy()
    v -= origin
    offset = np.einsum("ijkl,ijk->l", v, rho) / rho.sum() if mean == "mass" else v.mean(axis=(0, 1, 2))
    v -= offset
    return origin + offset


def density_velocity_spectrum(
    velocity: Any,
    density: Any,
    box_size: Any,
    k_edges: Any = None,
    *,
    density_power: float = 0.5,
    mean: str = "mass",
    remove_zero: bool = False,
) -> dict[str, Any]:
    """Measure shell sums of half the squared Fourier amplitudes of rho**p (v - u).

    Parameters
    ----------
    velocity : array-like
        Periodic cell velocities, shape (nx, ny, nz, 3), bare in km/s.
    density : array-like
        Cell densities in Msol/kpc³, matching the velocity grid.
    box_size : length or triple
        Physical periodic lengths, bare in kpc.
    k_edges : array-like, optional
        Angular wavenumber shell edges in inverse kpc.
    density_power : {0.5, 1/3}, default 0.5
        Exponent applied to the density weight.
    mean : {"mass", "volume", "none"}
        Reference velocity weighting, default mass.
    remove_zero : bool, default False
        Exclude the weighted zero mode from total_energy.

    Returns
    -------
    dict
        Longitudinal and transverse shell energies, zero and excluded modes and
        reference velocity in km/s.

    See Also
    --------
    velocity_spectrum : Analyze the velocity field without density weighting.

    Notes
    -----
    Use physical km/s, Msol/kpc³, kpc and inverse kpc on an xyz grid, with
    xyz vector components. Choose p=1/2 for kinetic energy per volume, or
    p=1/3 for a scale statistic with units density**(2/3) times speed squared.
    The decomposition applies to the weighted vector. The reference velocity
    u is the mass mean, volume mean or zero ('none'). Only the volume mean
    requires defined velocities in vacuum. All cells must have known density.

    Shells always exclude the weighted vector's zero mode, which can survive
    velocity centering. zero_energy reports it separately. total_energy
    includes it unless remove_zero=True. Other modes outside the supplied
    k range contribute to excluded_energy. Frequency conventions, Nyquist
    averaging and normalization follow velocity_spectrum.

    Examples
    --------
    The default mass mean removes a uniform translation even for an inhomogeneous
    medium.

    >>> import numpy as np
    >>> from pynbodyext.properties import density_velocity_spectrum
    >>> rho = np.arange(1, 28).reshape(3, 3, 3)
    >>> v = np.ones((3, 3, 3, 3))
    >>> out = density_velocity_spectrum(v, rho, 3)
    >>> np.testing.assert_allclose(out["total_energy"], 0, atol=1e-25)
    """
    if density_power not in (0.5, 1 / 3) or not isinstance(remove_zero, (bool, np.bool_)):
        raise ValueError("Choose density_power=0.5 or 1/3 and a boolean remove_zero.")
    v = _physical_array(velocity, "km s^-1", allow_missing=True)
    rho = _physical_array(density, _DENSITY)
    box = _physical_array(box_size, "kpc")
    _check_grid(v, box)
    if rho.shape != v.shape[:3] or np.any(rho < 0) or not np.any(rho > 0):
        raise ValueError("Supply matching nonnegative cell densities with positive total mass.")
    _reject_masked(k_edges)
    steps = np.broadcast_to(box, (3,)) / rho.shape
    frequencies = [2 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(rho.shape, steps, strict=True)]
    edges = _k_axis(k_edges, frequencies).edges
    reference = _reference(v, rho, mean)
    exponent = (1, 2) if density_power == 0.5 else (1, 3)
    unit = units.Unit("km s^-1") * units.Unit(_DENSITY) ** exponent
    v *= np.power(rho, density_power)[..., None]
    result = _spectrum(v, box, edges, remove_zero, unit)
    result["weighted_mean"] = result.pop("mean_velocity")
    result["zero_energy"] = result.pop("mean_energy")
    result.update(
        reference_velocity=SimArray(reference, "km s^-1"),
        density_power=density_power,
        mean=mean,
        remove_zero=remove_zero,
    )
    return result


def _xyz(data: Mapping[str, Any], field: str, *, vector: bool) -> tuple[Any, tuple[SimArray, ...]]:
    grid = _layout(data, field)
    if set(grid.axes) != set(_XYZ):
        raise ValueError("Supply all three spatial axes.")
    grid.regular_steps()
    values = data[field]
    expected = (*grid.shape, 3) if vector else grid.shape
    if np.shape(values) != expected or not units.has_unit(values):
        raise ValueError(f"Supply {field} with physical units and shape {expected}.")
    order = tuple(grid.axes.index(name) for name in _XYZ)
    return values.transpose((*order, 3) if vector else order), tuple(grid.edges[i] for i in order)


@PostprocessorBase.dataclass
class DensityVelocitySpectrum(PostprocessorBase[dict[str, Any]]):
    """Transform aligned velocity and density products in a periodic box.

    Parameters
    ----------
    k_edges : array-like, optional
        Angular wavenumber shell edges in inverse kpc.
    density_power : {0.5, 1/3}, default 0.5
        Exponent applied to the density weight.
    mean : {"mass", "volume", "none"}
        Reference velocity weighting, default mass.
    remove_zero : bool, default False
        Exclude the weighted zero mode from total_energy.
    velocity_field : str, default "values"
        Velocity field with xyz components in km/s.
    density_field : str, default "density"
        Mass density in Msol/kpc³.
    source : Pipeline
        Aligned velocity and density grids named velocity and density.

    Returns
    -------
    dict
        .run(sim).value contains longitudinal and transverse shell sums,
        zero_energy, excluded_energy and reference_velocity in km/s.

    See Also
    --------
    density_velocity_spectrum : Supply uniform arrays and explicit box lengths.

    Notes
    -----
    Supply a Pipeline with 'velocity' (a vector mean) and 'density' (mass
    per volume) grids. The transform periodically extends the supplied box.

    Transform density**p times the velocity relative to the chosen mean. For p =
    1/2, half the squared amplitudes measure kinetic energy per volume. Periodic
    extension of a finite cutout may introduce discontinuities.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import DensityVelocitySpectrum, ParticleDeposit
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"velocity": speed, "density": mass})
    >>> out = DensityVelocitySpectrum(source=src)(layer)
    >>> np.testing.assert_allclose(out["reference_velocity"], [10, 0, 0])
    >>> np.testing.assert_allclose(out["total_energy"], 0, atol=1e-25)
    """

    signature_name = "pynbodyext.properties.DensityVelocitySpectrum"
    k_edges: Any = None
    density_power: float = 0.5
    mean: str = "mass"
    remove_zero: bool = False
    velocity_field: str = "values"
    density_field: str = "density"

    def __post_init__(self) -> None:
        _reject_masked(self.k_edges)
        freeze_axis(self, "k_edges")

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Check grid alignment and decompose the density-weighted velocity field into Fourier modes."""
        v, edges = _xyz(value["velocity"], self.velocity_field, vector=True)
        rho, bounds = _xyz(value["density"], self.density_field, vector=False)
        if any(
            a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=0) for a, b in zip(edges, bounds, strict=True)
        ):
            raise ValueError("Velocity and density grids must have matching physical edges.")
        return density_velocity_spectrum(
            v,
            rho,
            [float(e[-1] - e[0]) for e in edges],
            self.k_edges,
            density_power=self.density_power,
            mean=self.mean,
            remove_zero=self.remove_zero,
        )
