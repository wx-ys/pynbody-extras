"""Radial projections and enclosed masses for particle samples."""

from math import hypot

import numpy as np


def spherical_membership(
    position: np.ndarray,
    present: np.ndarray,
    radius: np.ndarray,
    relative_error: np.ndarray,
    inner_fraction: float | None = None,
) -> dict[str, np.ndarray]:
    """Classify sampled positions relative to one outer radius per frame.

    Parameters
    ----------
    position : ndarray
        Centred Cartesian coordinates of shape (frames, queries, 3).
    present : ndarray
        Boolean availability mask of shape (frames, queries).
    radius : ndarray
        Outer radius per frame in the same length unit as position.
    relative_error : ndarray
        Nonnegative relative precision bound per frame for the radial cut.
    inner_fraction : float, optional
        Also evaluate this fraction of the outer radius, strictly between zero and one.

    Returns
    -------
    dict
        Boolean inside and boundary masks aligned with present. The optional
        inner sphere adds inner_inside and inner_boundary.

    Notes
    -----
    Compare the Euclidean distance from the origin to the radius. Exact
    equality and offsets within the specified relative error count as outside
    and set the boundary flag. Both masks are false for missing samples.
    Observed distances must be finite and observed radii finite and positive.
    The masks do not interpolate times or apply periodic wrapping.

    Examples
    --------
    A point at radius five is on the surface. The absent query has no status.

    >>> import numpy as np
    >>> from pynbodyext.kernels.radial import spherical_membership
    >>> xyz = np.array([[[3.0, 4.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    >>> present = np.array([[True, True, False]])
    >>> masks = spherical_membership(xyz, present, np.array([5.0]), np.zeros(1))
    >>> assert masks["inside"].tolist() == [[False, True, False]]
    >>> assert masks["boundary"].tolist() == [[True, False, False]]
    """
    if any(np.ma.is_masked(x) for x in (position, present, radius, relative_error)):
        raise ValueError("Use explicit sample presence for missing positions.")
    if (
        present.ndim != 2
        or present.dtype.kind != "b"
        or position.shape != (*present.shape, 3)
        or radius.shape != (len(present),)
        or relative_error.shape != radius.shape
    ):
        raise ValueError("Misaligned position, presence, radius or precision arrays.")
    observed = present.any(axis=1)
    if np.any(~np.isfinite(radius[observed]) | (radius[observed] <= 0)) or not np.all(
        np.isfinite(relative_error) & (relative_error >= 0)
    ):
        raise ValueError("Require positive observed radii and finite nonnegative precision.")
    if inner_fraction is not None and not 0 < inner_fraction < 1:
        raise ValueError("inner_fraction must lie in (0, 1).")
    xyz = np.asarray(position, dtype=float)
    distance = np.hypot.reduce(xyz, axis=-1)
    if not np.isfinite(distance[present]).all():
        raise ValueError("Observed distances must be finite.")
    result = {}

    def classify(prefix: str, limits: np.ndarray, error: np.ndarray) -> None:
        edge = limits[:, None]
        # Re-evaluate only near the cut with a single stable 3D norm. The
        # refinement band never widens membership for exact native inputs.
        near = present & (np.abs(distance - edge) <= 4 * np.finfo(float).eps * edge)
        if near.any():
            distance[near] = np.fromiter((hypot(*row) for row in xyz[near]), dtype=float, count=int(near.sum()))
        boundary = present & (np.abs(distance - edge) <= error[:, None] * edge)
        result[prefix + "boundary"] = boundary
        result[prefix + "inside"] = present & ~boundary & (distance < edge)

    classify("", radius, relative_error)
    if inner_fraction is not None:
        classify("inner_", radius * inner_fraction, relative_error + np.finfo(float).eps)
    return result


def radial_projection(
    pos: np.ndarray, vel: np.ndarray, radius: np.ndarray, hubble: float
) -> tuple[np.ndarray, np.ndarray]:
    """Project a finite (N, 3) sample onto its outward radial direction.

    Supply positive geometric radii and a scalar expansion rate in velocity
    per length. Return signed speeds and a mask of unresolved signs. Only
    position precision enters the rounding estimate for the expansion.
    """
    if any(np.ma.is_masked(a) for a in (pos, vel, radius, hubble)):
        raise ValueError("Radial projection requires complete inputs.")
    if radius.ndim != 1 or pos.shape != (len(radius), 3) or vel.shape != pos.shape or np.any(radius <= 0):
        raise ValueError("Supply matching (N, 3) positions and velocities and N positive radii.")
    # Per-term input rounding and a three-term dot product in double precision.
    # An absolute speed floor would also erase a small, well-resolved radial flow.
    u = np.finfo(float).eps / 2
    gamma = 3 * u / (1 - 3 * u)
    position_error = np.finfo(pos.dtype).eps / 2 if pos.dtype.kind == "f" else 0.0
    velocity_error = np.finfo(vel.dtype).eps / 2 if vel.dtype.kind == "f" else 0.0
    dot = np.einsum("ij,ij->i", pos, vel, dtype=float)
    magnitude = np.einsum(
        "ij,ij->i", np.abs(pos.astype(float, copy=False)), np.abs(vel.astype(float, copy=False)), dtype=float
    )
    speed = dot / radius
    bound = (position_error + velocity_error + gamma) * (magnitude / radius)
    if hubble:
        expansion = hubble * radius
        speed += expansion
        bound += (position_error + gamma) * np.abs(expansion)
    uncertain = (bound > 0) & (np.abs(speed) <= bound)
    speed[uncertain] = 0.0
    return speed, uncertain


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)


def validate_annuli(lo: np.ndarray, hi: np.ndarray) -> None:
    """Apply identical radial checks to live geometry and detached profiles."""
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Require finite nonnegative radii and positive widths.")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("Radial bins must be ordered and must not overlap.")


def overdensity_roots(radius: np.ndarray, mass: np.ndarray, density: float) -> tuple[np.ndarray, float]:
    """Find every spherical overdensity solution of a centred, discrete mass profile.

    Parameters
    ----------
    radius : ndarray
        One distance from the centre per particle, in the solver's radial coordinate.
    mass : ndarray
        Nonnegative masses in the same order.
    density : float
        Positive target in the corresponding mass and distance units.

    Returns
    -------
    ndarray
        Rows of lower endpoint, root and upper endpoint in increasing radius order.
    float
        Search limit, twice the outermost particle radius.

    Notes
    -----
    M(<r) includes a whole shell only above its radius. Between two
    occupied radii the enclosed mass is constant and admits at most one
    solution. A root exactly on the next shell uses the interior mass.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.kernels.radial import overdensity_roots
    >>> roots, limit = overdensity_roots(np.array([1.0]), np.array([3.375]), 3 / (4 * np.pi))
    >>> assert limit == 2 and np.allclose(roots, [[1, 1.5, 2]])
    """
    if np.ma.is_masked(radius) or np.ma.is_masked(mass):
        raise ValueError("Spherical overdensity needs complete radii and masses.")
    raw, weights = np.asarray(radius), np.asarray(mass)
    if weights.ndim != 1 or raw.shape != weights.shape or not len(weights):
        raise ValueError("Supply nonempty aligned radius and mass vectors.")
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Expected finite nonnegative radii.")
    if weights.dtype.kind not in "iuf" or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Expected finite nonnegative masses.")
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Expected a finite positive target density.")

    distance = raw.astype(float, copy=False)
    # A deterministic secondary order keeps same-shell mass sums independent
    # of the input permutation. Test only the end of each complete shell.
    order = np.lexsort((weights, distance))
    radii = distance[order]
    last = np.r_[radii[1:] != radii[:-1], True]
    lower = radii[last]
    limit = 2 * float(lower[-1])
    enclosed = np.cumsum(weights[order], dtype=float)[last]
    if not np.isfinite(limit) or not np.isfinite(enclosed[-1]):
        raise ValueError("Rescale the position or mass unit for spherical overdensity.")
    upper = np.r_[lower[1:], limit]
    with np.errstate(over="ignore", under="ignore"):
        solution = np.cbrt(enclosed / density * (3 / (4 * np.pi)))
    # A volume outside the floating-point range may still have a finite radius.
    extreme = (solution == 0) | ~np.isfinite(solution)
    solution[extreme] = np.cbrt(enclosed[extreme]) * np.cbrt(3 / (4 * np.pi)) / np.cbrt(density)
    # The radial norm (three components and a square root) and the
    # volume-to-radius conversion can straddle a shell by a few rounding
    # steps. At equality the shell mass belongs to the next interval.
    radial_eps = np.finfo(raw.dtype).eps if raw.dtype.kind == "f" else 0.0
    resolution = (2 * float(radial_eps) + 2 * np.finfo(float).eps) * solution
    at_upper = np.abs(solution - upper) <= resolution
    solution[at_upper] = upper[at_upper]
    valid = (solution - lower > resolution) & (solution <= upper)
    return np.column_stack((lower[valid], solution[valid], upper[valid])), limit
