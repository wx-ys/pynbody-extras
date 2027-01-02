"""Reusable orbit libraries, replay and random sampling of a discrete distribution."""

from __future__ import annotations

from pathlib import Path  # noqa: TC003 - public library signature
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.orbits import figure_vectors
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_units import SPEED, TIME
from pynbodyext.util._integers import as_integer

from .contributions import OrbitContributions, contributions
from .fit import WeightFit, fit_weights
from .integration import reduce_library
from .maps import intrinsic_geometry, projected_geometry
from .starts import OrbitStarts, weight_vector
from .storage import OrbitStorage, iter_blocks


class OrbitSample(OrbitStorage, Measurement):
    """Weighted phase samples of a discrete distribution in kpc, km/s and Msol.

    Notes
    -----
    The orbit_index and optional source_ids are provenance. Sampling an
    orbit twice does not make two particles with the same persistent ID.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts, build_library
    >>> from pynbodyext.properties import fit_potential
    >>> field = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    >>> lib = build_library(field, orbit_starts([1, 0, 0], [0, 40, 0]), dt=0.1, steps=20)
    >>> draw = lib.resample([2.0], 10, seed=9)
    >>> assert len(draw.snapshot().star) == 10
    """

    def snapshot(self) -> Any:
        """Create synthetic stars with no invented persistent particle IDs."""
        import pynbody

        sim = pynbody.new(star=len(self["mass"]))
        for key, name in (("pos", "position"), ("vel", "velocity"), ("mass", "mass")):
            sim[key] = self[name].copy()
        return sim


class OrbitLibrary(OrbitStorage, Measurement):
    """Timed unit occupations in one fixed potential, independent of the fitted masses.

    Attributes
    ----------
    starts : OrbitStarts
        Original inertial launch rows, labels and optional tracer identifiers.
    valid, reason : ndarray
        Eligible orbits and per-column reasons. Failed columns retain their index.
    dwell, time : ndarray and SimArray
        Occupation weights and the original output clock in Myr.
    requested_backend, backend, component_backends : str, str and tuple
        Library request, actual potential evaluator and ordered implementations.
        For a measured track, retain the producer's evidence when available.
    adaptive_batch_stops : tuple
        Exclusive ends of DOP853 integration groups after failure isolation.
        Empty for fixed steps or supplied tracks.
    mean_radius, mean_lz : SimArray
        Full-clock mean spherical radius and signed axial angular momentum.
    circularity, epsilon : ndarray
        Mean Lz divided by rms radius times rms speed, and mean Lz divided
        by Jc(E) on a unique stable reference branch when available.
    family, diffusion, omega : ndarray
        Optional frequency evidence. Unclassified rows remain explicit.
    potential_quality, in_sample_bounds : dict and ndarray, optional
        Adaptive fit decision and coverage over the entire saved track.
        A failed budget or uncovered path withholds candidate family labels.
        The numerical validity of the integration is reported separately.
    circle_in_sample_bounds : ndarray, optional
        Coverage of matched circular orbits when the static model is available.
    cycles, effective_cycles : ndarray
        Half-crossing counts per coordinate and their maximum.
    signature : str
        Identity of the physical settings, ordered samples and diagnostics.

    See Also
    --------
    build_library : Construct from a potential or a detached trajectory.
    OrbitOccupations : Reduce an upstream integration in a calculation graph.

    Notes
    -----
    Treat arrays as read-only. A finite library can miss whole regions of
    phase space. The reduced measure resolves inertial velocities on figure
    axes, so a single detector represents a single pattern orientation.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts, build_library
    >>> from pynbodyext.properties import fit_potential
    >>> field = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    >>> lib = build_library(field, orbit_starts([1, 0, 0], [0, 40, 0]), dt=0.1, steps=20)
    >>> assert lib.valid[0] and len(lib.dwell) == 21
    """

    if TYPE_CHECKING:
        starts: OrbitStarts
        requested_backend: str
        backend: str
        component_backends: tuple[str, ...]
        adaptive_batch_stops: tuple[int, ...]
        n_columns: int
        valid: np.ndarray
        reason: np.ndarray
        potential_quality: dict[str, Any]
        in_sample_bounds: np.ndarray
        circle_in_sample_bounds: np.ndarray
        family: np.ndarray
        signature: str
        time: SimArray
        dwell: np.ndarray
        integration: dict[str, Any]
        sampled: bool
        mean_radius: SimArray
        mean_lz: SimArray
        circularity: np.ndarray
        epsilon: np.ndarray
        orbit_index: np.ndarray
        effective_cycles: np.ndarray
        frame: str

    def intrinsic(
        self,
        grid: Any,
        *,
        moments: bool = True,
        mass_to_light: Any = None,
        light_unit: str = "1",
        path: str | Path | None = None,
    ) -> OrbitContributions:
        """Accumulate 3D density and Cartesian first and second moments.

        Pass fixed x, y, z Bin1D axes joined with @, or three edge arrays
        in kpc. Supply a scalar or per-orbit mass_to_light in solar masses
        per light_unit to model luminosity. A path streams to a new file.
        """
        return contributions(self, intrinsic_geometry(grid, moments), mass_to_light, light_unit, path)

    def project(
        self,
        camera: Any,
        *,
        velocity_edges: Any = None,
        psf: Any = None,
        systemic_velocity: Any = 0.0,
        moments: bool = True,
        mass_to_light: Any = None,
        light_unit: str = "1",
        path: str | Path | None = None,
    ) -> OrbitContributions:
        """Project onto a Camera with optional LOS velocity edges in km/s.

        Positive speed is along the normal after subtracting systemic_velocity.
        The PSF is a nonnegative odd image kernel applied before any ratios.
        Include a margin in the camera for seeing from neighbouring pixels.
        Supply mass_to_light per orbit or as a scalar for light weighting.
        Use a path for disk-backed sparse columns.
        """
        geometry = projected_geometry(camera, velocity_edges, psf, systemic_velocity, moments)
        return contributions(self, geometry, mass_to_light, light_unit, path)

    def fit(self, *constraints: Any, **options: Any) -> WeightFit:
        """Solve fit_weights with this library's valid orbits and family evidence."""
        return fit_weights(*constraints, library=self, **options)

    def _sample(self, columns: np.ndarray, node: np.ndarray, mass: np.ndarray, inertial: bool) -> OrbitSample:
        count = len(columns)
        points = np.empty((count, 6))
        time = np.empty(count)
        # One pass over a disk-backed library, independent of the random output order.
        order = np.argsort(columns, kind="stable")
        sorted_columns = columns[order]
        for rows, block in iter_blocks(self):
            i, j = np.searchsorted(sorted_columns, [rows.start, rows.stop])
            destination = order[i:j]
            source = columns[destination] - rows.start, node[destination]
            points[destination] = block["phase"][source]
            index = block["index"][source] if self.sampled else node[destination]
            time[destination] = np.asarray(self.time)[index]
        q, v = points[:, :3], points[:, 3:]
        if inertial:
            omega, phase = self.integration["pattern_speed"], self.integration["phase"]
            q, v = (figure_vectors(a, time, omega, phase, inverse=True) for a in (q, v))
        ids = self.starts.ids
        return OrbitSample(
            position=SimArray(q, "kpc"),
            velocity=SimArray(v, SPEED),
            mass=SimArray(mass, "Msol"),
            time=SimArray(time, TIME),
            orbit_index=columns,
            source_ids=None if ids is None else ids[columns],
            tags={k: val[columns] for k, val in self.starts.tags.items()},
            frame="inertial at individual epochs" if inertial else self.frame,
            library_signature=self.signature,
        )

    def replay(self, weights: Any = None, *, inertial: bool = False) -> OrbitSample:
        """Expand positive columns into their timed quadrature samples, in orbit order.

        Omitting weights assigns one solar mass to each eligible column.
        Set inertial=True for the original trajectory orientation at each
        epoch. This setting smears a rotating figure if used for projection.
        """
        w = self.valid.astype(float) if weights is None else weight_vector(weights, self.signature, self.valid)
        selected = np.flatnonzero(w)
        mass = (w[selected, None] * self.dwell).ravel()
        return self._sample(
            np.repeat(selected, len(self.dwell)), np.tile(np.arange(len(self.dwell)), len(selected)), mass, inertial
        )

    def resample(self, weights: Any, count: int, *, seed: int = 0) -> OrbitSample:
        """Draw equal masses with replacement by fitted mass and then by residence time."""
        n = as_integer(count, "count")
        rng = np.random.default_rng(as_integer(seed, "seed", 0))
        w = weight_vector(weights, self.signature, self.valid)
        total = w.sum()
        if total <= 0:
            raise ValueError("Resampling requires positive mass.")
        columns = rng.choice(len(w), size=n, p=w / total)
        node = rng.choice(len(self.dwell), size=n, p=self.dwell)
        sample = self._sample(columns, node, np.full(n, total / n), False)
        sample["seed"] = seed
        return sample


def build_library(
    potential: Any,
    starts: OrbitStarts | None = None,
    *,
    max_samples: int | None = 256,
    seed: int = 0,
    max_drift: float | None = 1e-3,
    min_cycles: float = 0.0,
    escape_radius: Any = None,
    classify: bool = False,
    bar_angle: Any = 0.0,
    batch_size: int = 256,
    workers: int = 1,
    backend: str = "auto",
    field_id: str | None = None,
    path: str | Path | None = None,
    **integration: Any,
) -> OrbitLibrary:
    """Integrate a set of starts once or reduce a measured OrbitTrack into a reusable library.

    Parameters
    ----------
    potential : PotentialModel, callable or OrbitTrack
        Fixed field or previously measured trajectories. A track already
        carries its own integration settings and starts.
    starts : OrbitStarts, optional
        Inertial initial conditions from orbit_starts or start_space.
        With a track, preserve tracer IDs and tags by passing the matching
        starts. They must reproduce its ordered initial conditions exactly.
    max_samples, seed : int or None and int, optional
        Maximum nodes per orbit for reprojection. Beyond this limit draw
        one node per equal-time stratum of the trapezoidal measure. None
        retains all output times. Diagnostics always use the full track.
    max_drift, min_cycles, escape_radius : optional
        Reject excessive or undefined relative drift (None disables this
        cut), too few coordinate cycles, or any saved radius above an
        explicit kpc threshold. A crossing is an operational escape cut.
    classify, bar_angle : bool and angle, optional
        Measure candidate families with two lines per window when at least
        32 samples are available. The angle in radians affects evidence only.
    batch_size, workers : int, optional
        Bound the number of orbits per integration and concurrent batches.
        Use thread-safe callbacks. Adaptive error control is per batch.
    backend : {"auto", "native", "numpy"}, optional
        Select the potential evaluator. A specific request must match every
        prepared component. External callbacks and measured tracks require auto.
    field_id : str, optional
        Version and parameters of a callback, matching any start_space
        label. A prepared particle field also includes the source and
        solver identity. For other callbacks only a name or label and
        the realized measurements are known.
    path : path-like, optional
        Stream phase samples to a new HDF5 product instead of retaining them.
    **integration
        Parameters of integrate_orbit including dt in Myr and steps. A
        systematic launch supplies its own pattern_speed, phase and start.

    Returns
    -------
    OrbitLibrary
        Reusable unit contributions with conservation and coverage evidence.

    See Also
    --------
    orbit_starts : Use measured initial conditions.
    start_space : Select systematic initial conditions.
    OrbitOccupations : Share a trajectory with frequency analysis.

    Notes
    -----
    Confirm convergence with a longer baseline, finer integration, denser
    output and a larger occupancy sample. A low drift is insufficient.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import build_library, orbit_starts
    >>> def field(q):
    ...     return 5000 * (q * q).sum(1), -10000 * q
    >>> lib = build_library(field, orbit_starts([1, 0, 0], [0, 100, 0]), dt=0.2, steps=512)
    >>> bool(lib.valid[0])
    True
    """
    result = OrbitLibrary()
    reduce_library(
        result,
        potential,
        starts,
        integration,
        max_samples=max_samples,
        seed=seed,
        max_drift=max_drift,
        min_cycles=min_cycles,
        escape_radius=escape_radius,
        classify=classify,
        bar_angle=bar_angle,
        batch_size=batch_size,
        workers=workers,
        backend=backend,
        field_id=field_id,
        path=path,
    )
    return result
