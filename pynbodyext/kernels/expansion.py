"""Numerical plans for nested spherical projections and cylindrical gravity samples."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from pynbodyext.kernels import _cylindrical, _scf
from pynbodyext.kernels._mode_statistics import GridMoments
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units


def matched_scale(half_mass_radius: float, basis: str) -> float:
    """Convert a spherical half-mass radius into the zeroth-order scale."""
    ratio = np.sqrt(2 ** (2 / 3) - 1) if basis == "plummer" else 1 / (1 + np.sqrt(2))
    return float(half_mass_radius * ratio)


def protected_modes(protect: Iterable[Any]) -> tuple[int | tuple[int, int, int], ...]:
    """Normalize protected orders and individual real (n,l,m) pairs."""
    modes: list[int | tuple[int, int, int]] = []
    for spec in protect:
        if isinstance(spec, (list, tuple)) and len(spec) == 3:
            n, l, m = (as_integer(i, "protect", 0) for i in spec)
            if n > _scf.MAX_ORDER or l > _scf.MAX_DEGREE or m > l:
                raise ValueError("Invalid protected mode in protect.")
            modes.append((n, l, m))
        else:
            m = as_integer(spec, "protect", 0)
            if m > _cylindrical.MAX_HARMONIC:
                raise ValueError(f"Use harmonic orders through {_cylindrical.MAX_HARMONIC} for protect.")
            modes.append(m)
    return tuple(modes)


def _automatic(
    kind: str, targets: np.ndarray, half: float, eps: float | np.ndarray | None, count: int
) -> Iterator[dict[str, Any]]:
    """Build a finite comparison set, resolving the plane and the sampled core."""
    if kind not in ("auto", "scf", "cylindrical"):
        raise ValueError("Choose auto, scf, cylindrical or a sequence of candidates.")
    if kind != "cylindrical" and half > 0:
        for basis in ("hernquist", "plummer"):
            for factor in (1.0, 0.5, 2.0):
                scale = matched_scale(half, basis) * factor
                for n, l, symmetry, shrinkage in (
                    (0, 0, "none", 0.0),
                    (4, 2, "none", 0.0),
                    (8, 4, "none", 0.0),
                    (8, 4, "axisymmetric", 0.0),
                    (8, 4, "triaxial", 0.0),
                    (8, 4, "none", 1.0),
                ):
                    yield {
                        "kind": "scf",
                        "basis": basis,
                        "scale_radius": scale,
                        "nmax": n,
                        "lmax": l,
                        "symmetry": symmetry,
                        "shrinkage": shrinkage,
                    }
                if factor == 1.0:
                    # Refine the radial profile without spending the term budget
                    # on angular structure. Both reuse the same projection.
                    for n in (4, 8):
                        yield {"basis": basis, "scale_radius": scale, "nmax": n, "lmax": 0}
    if kind == "scf" or eps is None or isinstance(eps, np.ndarray):
        return
    r = max(1.25 * float(np.hypot(targets[:, 0], targets[:, 1]).max()), 4 * eps)
    z = max(1.25 * float(np.abs(targets[:, 2]).max()), 4 * eps)
    # Nested knots include z=0 exactly. Every other knot of the fine
    # grid belongs to the coarse grid. The target sample fixes support.
    radial = eps * np.sinh(np.linspace(0, np.arcsinh(r / eps), 25))
    upper = eps * np.sinh(np.linspace(0, np.arcsinh(z / eps), 13))
    height = np.r_[-upper[:0:-1], upper]
    for theta in (0.0, 0.4) if count <= 25000 else (0.25, 0.5):
        for stride, nphi, mmax in ((2, 12, 0), (2, 12, 2), (1, 24, 2), (1, 24, 6)):
            yield {
                "kind": "cylindrical",
                "radii": radial[::stride],
                "heights": height[::stride],
                "nphi": nphi,
                "mmax": mmax,
                "theta": theta,
            }


def _candidate(
    spec: Mapping[str, Any], half: float, eps: float | np.ndarray | None, context: dict[str, float]
) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise ValueError("Supply each candidate as a mapping.")
    kind = spec.get("kind", "scf")
    if kind == "scf":
        known = {"kind", "basis", "scale_radius", "nmax", "lmax", "symmetry", "shrinkage"}
        if extra := spec.keys() - known:
            raise ValueError(f"Unknown SCF candidate settings {extra}.")
        basis, symmetry = spec.get("basis", "hernquist"), spec.get("symmetry", "none")
        n, l = _scf.orders(spec.get("nmax", 8), spec.get("lmax", 4), symmetry, basis)
        radius = spec.get("scale_radius")
        scale = (
            matched_scale(half, basis) if radius is None else scalar_in_units(radius, "kpc", "scale_radius", **context)
        )
        strength = scalar_in_units(spec.get("shrinkage", 0.0), None, "shrinkage")
        if not 0 < scale < np.inf or strength < 0:
            raise ValueError("Require a positive scale_radius and nonnegative shrinkage.")
        return {
            "kind": kind,
            "basis": basis,
            "scale_radius": scale,
            "nmax": n,
            "lmax": l,
            "symmetry": symmetry,
            "shrinkage": strength,
        }
    if kind == "central_mass":
        if set(spec) != {"kind"}:
            raise ValueError("A central_mass candidate uses only the component's Plummer softening.")
        return {"kind": kind}
    if kind != "cylindrical":
        raise ValueError("Candidate kind must be scf, cylindrical or central_mass.")
    if eps is None or isinstance(eps, np.ndarray):
        raise ValueError("Cylindrical fits require one positive softening per component.")
    if extra := spec.keys() - {"kind", "radii", "heights", "nphi", "mmax", "theta", "shrinkage"}:
        raise ValueError(f"Unknown cylindrical candidate settings {extra}.")
    r, z, _, m, p, theta, _ = _cylindrical.settings(
        spec.get("radii"),
        spec.get("heights"),
        eps,
        spec.get("mmax", 4),
        spec.get("nphi", 32),
        spec.get("theta", 0.0),
        1,
        context,
    )
    if theta > 1:
        raise ValueError("Use a tree opening theta at most one.")
    strength = scalar_in_units(spec.get("shrinkage", 0.0), None, "shrinkage")
    if strength < 0:
        raise ValueError("Require nonnegative shrinkage.")
    return {"kind": kind, "radii": r, "heights": z, "nphi": p, "mmax": m, "theta": theta, "shrinkage": strength}


def plans(
    candidates: Any,
    targets: np.ndarray,
    half: float,
    eps: float | np.ndarray | None,
    count: int,
    context: dict[str, float],
    *,
    central: bool = False,
) -> list[dict[str, Any]]:
    """Validate all settings before the first projection or tree traversal."""
    if central and (candidates is None or isinstance(candidates, str) and candidates == "auto"):
        return [{"kind": "central_mass"}]
    if candidates is None or isinstance(candidates, str):
        candidates = _automatic(candidates or "auto", targets, half, eps, count)
    if isinstance(candidates, Mapping):
        candidates = (candidates,)
    result = [_candidate(c, half, eps, context) for c in candidates]
    if not result:
        raise ValueError("No candidates. Supply a positive scale_radius or softening for a central point mass.")
    if not central and any(c["kind"] == "central_mass" for c in result):
        raise ValueError("A central_mass requires all positive masses at the origin and one common Plummer softening.")
    return result


def cost(spec: dict[str, Any], count: int, order: int, bootstrap: int = 0) -> tuple[int, int, int]:
    """Return retained scalars, estimated work for a standalone fit and per target."""
    if spec["kind"] == "central_mass":
        return 1, count, 1
    if spec["kind"] == "scf":
        n, l = spec["nmax"] + 1, spec["lmax"]
        harmonics = _scf.harmonic_count(spec["symmetry"], l)
        dense = n * (l + 1) ** 2
        projected = n * harmonics if spec["symmetry"] == "axisymmetric_even" else dense
        return n * harmonics, (bootstrap + 1) * count * projected, dense
    rings = len(spec["radii"]) * len(spec["heights"])
    modes = 2 * spec["mmax"] + 1
    visits = float(count)
    build = 0
    if theta := spec["theta"]:
        depth = np.log2(count + 1)
        visits = min(count, (order + 1) * depth / theta**3)
        build = int(count * depth)
    return (
        rings * modes,
        (bootstrap + 1) * (build + int(rings * spec["nphi"] * visits)) + 16 * rings * modes,
        16 * modes,
    )


def _subset(outer: dict[str, Any], inner: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int] | None:
    if outer["theta"] != inner["theta"] or outer["nphi"] % inner["nphi"]:
        return None
    stride = outer["nphi"] // inner["nphi"]
    # Only share exactly equal coordinates and angular increments.
    phase = np.arange(inner["nphi"])
    if not np.array_equal(phase * stride * (2 * np.pi / outer["nphi"]), phase * (2 * np.pi / inner["nphi"])):
        return None
    indices = []
    for key in ("radii", "heights"):
        x, y = outer[key], inner[key]
        rows = np.searchsorted(x, y)
        if (rows >= len(x)).any() or not np.array_equal(x[rows], y):
            return None
        indices.append(rows)
    return indices[0], indices[1], stride


def _grid_fits(
    plans: dict[int, dict[str, Any]],
    solver: Any,
    eps: float,
    kernel: str,
    threads: int,
    usage: dict[str, int],
    templates: _cylindrical.GridTemplates,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Sample largest grids first and reuse only compatible nested subsets."""

    def size(k: int) -> int:
        cfg = plans[k]
        return len(cfg["radii"]) * len(cfg["heights"]) * cfg["nphi"]

    pending = sorted(plans, key=size, reverse=True)
    while pending:
        first = pending[0]
        cfg = plans[first]
        r, z, p = cfg["radii"], cfg["heights"], cfg["nphi"]
        template = templates.get(r, z, p)
        values = _cylindrical.sample(solver, r, z, p, cfg["theta"], threads, template=template)
        usage["gravity_samples"] += size(first)
        usage["gravity_queries"] = usage.get("gravity_queries", 0) + len(template)
        groups: dict[tuple[bytes, bytes, int], list[int]] = {}
        for j in pending.copy():
            s = plans[j]
            if _subset(cfg, s) is not None:
                pending.remove(j)
                groups.setdefault((s["radii"].tobytes(), s["heights"].tobytes(), s["nphi"]), []).append(j)
        for group in groups.values():
            s = plans[group[0]]
            subset = _subset(cfg, s)
            assert subset is not None
            ir, iz, skip = subset
            samples = values if first in group else values[ir[:, None], iz[None, :], ::skip]
            modes = _cylindrical.modes(samples, max(plans[j]["mmax"] for j in group))
            for j in group:
                yield (
                    j,
                    {
                        "kind": "cylindrical",
                        "radii": s["radii"],
                        "heights": s["heights"],
                        "softening": eps,
                        "kernel": kernel,
                        "nphi": s["nphi"],
                        "theta": s["theta"],
                        "coefficients": modes[..., : 2 * plans[j]["mmax"] + 1].copy(),
                    },
                )


def _grid_statistics(
    plans: dict[int, dict[str, Any]],
    resampled: Iterable[Any],
    eps: float,
    kernel: str,
    threads: int,
    usage: dict[str, int],
    count: int,
    templates: _cylindrical.GridTemplates,
) -> dict[int, GridMoments]:
    """Resample changing particle weights. Share one coefficient table per grid and draw."""
    largest: dict[tuple[bytes, bytes, int, float], int] = {}
    stats = {}
    unique = {}
    for i, c in sorted(plans.items(), key=lambda item: item[1]["mmax"], reverse=True):
        r, z = c["radii"], c["heights"]
        key = (r.tobytes(), z.tobytes(), c["nphi"], c["theta"])
        if key not in largest:
            unique[i] = c
            largest[key] = i
            stats[i] = GridMoments((len(r), len(z), 2 * c["mmax"] + 1))
        else:
            stats[i] = stats[largest[key]]
    scratch = {"gravity_samples": 0}
    for solver in resampled:
        for i, model in _grid_fits(unique, solver, eps, kernel, threads, scratch, templates):
            stats[i].add(model["coefficients"])
        del solver
    if count > 1 and next(iter(stats.values())).count < 2:
        raise ValueError("Need at least two positive-mass bootstrap draws.")
    for counter in ("gravity_queries", "gravity_samples"):
        usage[f"bootstrap_{counter}"] = usage.get(f"bootstrap_{counter}", 0) + scratch.get(counter, 0)
    return stats


def fit_components(
    xyz: np.ndarray,
    mass: np.ndarray,
    specs: dict[int, dict[str, Any]],
    solver: Any,
    eps: float | np.ndarray | None,
    kernel: str,
    threads: int,
    bootstrap: int,
    seed: int,
    protect: tuple[int | tuple[int, int, int], ...],
    usage: dict[str, int],
    resampled: Iterable[Any],
) -> Iterator[tuple[int, dict[str, Any], dict[str, np.ndarray] | None]]:
    """Share one projection or gravity grid hierarchy within a single source partition."""
    groups: dict[tuple[str, float], list[int]] = {}
    grids = {}
    total = float(mass.sum())
    for i, c in specs.items():
        if c["kind"] == "scf":
            groups.setdefault((c["basis"], c["scale_radius"]), []).append(i)
        elif c["kind"] == "central_mass":
            # The exact softened point potential is the Plummer monopole of
            # mass M. An SCF projection of the unsoftened delta gives 16M/(3 pi).
            yield (
                i,
                {
                    "kind": "scf",
                    "basis": "plummer",
                    "scale_radius": eps,
                    "symmetry": "none",
                    "mass": total,
                    "count": len(xyz),
                    "coefficients": np.array([[total]]),
                },
                None,
            )
        else:
            grids[i] = c
    for (basis, scale), group in groups.items():
        n = max(specs[j]["nmax"] for j in group)
        degree = max(specs[j]["lmax"] for j in group)
        projection = _scf.project_statistics(
            xyz,
            mass,
            scale,
            n,
            degree,
            basis,
            bootstrap=bootstrap,
            seed=seed,
            even_zonal=all(specs[j]["symmetry"] == "axisymmetric_even" for j in group),
        )
        usage["projections"] += 1
        for j in group:
            c = specs[j]
            fitted, stats = _scf.truncate(projection, c["nmax"], c["lmax"], c["symmetry"], c["shrinkage"], protect)
            component = {
                "kind": "scf",
                "basis": basis,
                "scale_radius": scale,
                "symmetry": c["symmetry"],
                "mass": total,
                "count": len(xyz),
                "coefficients": fitted,
            }
            yield j, component, stats
    if grids:
        assert isinstance(eps, float)
        templates = _cylindrical.GridTemplates()
        moments = (
            _grid_statistics(grids, resampled, eps, kernel, threads, usage, int(np.count_nonzero(mass)), templates)
            if bootstrap
            else {}
        )
        for j, component in _grid_fits(grids, solver, eps, kernel, threads, usage, templates):
            component.update(mass=total, count=len(xyz))
            if j in moments:
                component["coefficients"], summary = moments[j].filtered(
                    component["radii"], component["heights"], component["coefficients"], grids[j]["shrinkage"], protect
                )
                yield j, component, summary
            else:
                yield j, component, None
        usage["grid_templates"] = usage.get("grid_templates", 0) + templates.created
