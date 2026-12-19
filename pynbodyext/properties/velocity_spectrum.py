"""Volume-weighted kinetic energy spectra on a periodic Cartesian mesh."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

__all__ = ["velocity_spectrum"]

_ENERGY = "km^2 s^-2"


def _physical_array(value: Any, target: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError("The input grid, box and wavenumbers must be real.")
    scale = value.units.ratio(target) if units.has_unit(value) else 1.0
    array = np.asarray(array, dtype=float) * scale
    if not np.isfinite(array).all():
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
    """
    v = _physical_array(velocity, "km s^-1")
    box = _physical_array(box_size, "kpc")
    edges = _physical_array(k_edges, "kpc^-1")
    if v.ndim != 4 or v.shape[-1] != 3 or min(v.shape[:3]) < 2:
        raise ValueError("velocity requires a grid of shape (nx, ny, nz, 3) with at least two cells per axis.")
    if box.shape not in ((), (3,)) or np.any(box <= 0):
        raise ValueError("box_size requires one or three positive lengths.")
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
    return {
        "k_edges": SimArray(edges, "kpc^-1"),
        "mode_count": count,
        "nyquist_mode_count": aliased_count,
        "energy": SimArray(shell, _ENERGY),
        "longitudinal_energy": SimArray(parallel, _ENERGY),
        "transverse_energy": SimArray(perpendicular, _ENERGY),
        "mean_velocity": SimArray(mean, "km s^-1"),
        "mean_energy": SimArray(bulk, _ENERGY),
        "excluded_energy": SimArray(excluded, _ENERGY),
        "total_energy": SimArray(shell.sum() + excluded + (0 if subtract_mean else bulk), _ENERGY),
    }
