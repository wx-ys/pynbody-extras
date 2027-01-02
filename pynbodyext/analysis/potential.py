"""Fit and reuse detached gravitational potential expansions in a specified physical frame."""

import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.orbits import OrbitTrack, PreparedOrbitField, integrate_orbit
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import _cylindrical, _scf
from pynbodyext.kernels._orbit_units import ACCELERATION, ENERGY, GRAVITY, Field, ResolvedField, physical, vectors
from pynbodyext.kernels.expansion import matched_scale
from pynbodyext.kernels.field_diagnostics import DENSITY, TIDAL, derivatives, inside_sample
from pynbodyext.kernels.gravity_options import FMM
from pynbodyext.kernels.weighted_quantiles import weighted_percentiles
from pynbodyext.products._potential import read_model, write_model
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import alignment_basis

__all__ = [
    "PotentialModel",
    "direct_field",
    "particle_field",
    "fit_potential",
    "fit_cylindrical_potential",
    "isochrone_potential",
]


def check_kernel(kernel: str) -> None:
    """Require an explicit softened force law before using the particle solver."""
    if not isinstance(kernel, str) or kernel not in ("plummer", "spline"):
        raise ValueError("kernel must be plummer or spline.")


def _sources(positions: Any, masses: Any) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    context: dict[str, float] = {}
    if masses is None:
        if not isinstance(positions, SimSnap):
            raise ValueError("Supply a snapshot or both positions and masses.")
        snap = positions
        context.update(snap.conversion_context())
        positions, masses = snap["pos"], snap["mass"]
        if not units.has_unit(positions) or not units.has_unit(masses):
            raise ValueError("Snapshot pos and mass require physical or convertible units.")
    xyz = vectors(positions, "kpc", "positions", context)
    mass = physical(masses, "Msol", "masses", context)
    if xyz.ndim != 2 or mass.shape != (len(xyz),):
        raise ValueError("Expected positions (N, 3) and masses (N,).")
    if (mass < 0).any() or not 0 < mass.sum() < np.inf:
        raise ValueError("Use nonnegative masses with a positive finite total.")
    return xyz, mass, context


def _positive(value: Any, name: str) -> float:
    number = scalar_in_units(value, None, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive.")
    return number


def _compile(c: dict[str, Any], gravity: float, backend: str) -> ResolvedField:
    if isinstance(c, dict) and c.get("kind") == "isochrone":
        if set(c) != {"kind", "mass", "scale_radius", "vertical_scale"}:
            raise ValueError("Invalid analytic potential component.")
        if backend not in ("auto", "numpy"):
            raise ValueError("Use auto or numpy for the analytic field.")
        mu = gravity * _positive(c["mass"], "mass")
        a = scalar_in_units(c["scale_radius"], None, "scale_radius")
        b = scalar_in_units(c["vertical_scale"], None, "vertical_scale")
        if not (a == b == 0 or 0 < b <= a):
            raise ValueError("Require 0 < vertical_scale <= scale_radius or two zero scales.")
        return ResolvedField(_isochrone(mu, a, b), ("numpy",))
    common = {"kind", "mass", "count", "coefficients"}
    if not isinstance(c, dict) or not common <= c.keys():
        raise ValueError("Incomplete potential component.")
    _positive(c["mass"], "mass")
    as_integer(c["count"], "count")
    a = c["coefficients"]
    if not isinstance(a, np.ndarray) or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("Expected finite floating point potential coefficients.")
    if c["kind"] == "scf" and set(c) == common | {"scale_radius", "symmetry", "basis"}:
        if a.ndim != 2 or round(np.sqrt(a.shape[1])) ** 2 != a.shape[1]:
            raise ValueError("Expected (nmax+1, (lmax+1)^2) coefficients.")
        _scf.orders(a.shape[0] - 1, int(np.sqrt(a.shape[1])) - 1, c["symmetry"], c["basis"])
        return _scf.scf_field(a, _positive(c["scale_radius"], "scale_radius"), gravity, backend, c["basis"])
    grid = common | {"radii", "heights", "nphi", "softening", "theta"}
    if c["kind"] == "cylindrical" and grid <= c.keys():
        r = physical(c["radii"], "kpc", "radii")
        z = physical(c["heights"], "kpc", "heights")
        if r.ndim != 1 or z.ndim != 1 or a.ndim != 3 or a.shape[:2] != (len(r), len(z)) or a.shape[2] % 2 != 1:
            raise ValueError("Expected (nr, nz, 2*mmax+1) cylindrical coefficients.")
        _cylindrical.check_grid(r, z, a.shape[-1] // 2, c["nphi"], _positive(c["softening"], "softening"))
        if set(c) == grid | {"kernel", "method", "multipole_order"}:
            _cylindrical.sampling(c["method"], c["theta"], c["multipole_order"])
        elif set(c) != grid | {"kernel"}:
            raise ValueError("Expected a cylindrical sampling kernel and no extra component fields.")
        check_kernel(c["kernel"])
        if not 0 <= scalar_in_units(c["theta"], None, "theta") < np.inf or np.any(a[0, :, 1:] != 0):
            raise ValueError("Invalid cylindrical sampling metadata or axial coefficients.")
        return _cylindrical.cylindrical_field(r.copy(), z.copy(), a, backend)
    raise ValueError("Unknown potential kind or unexpected component fields.")


def _isochrone(mu: float, a: float, b: float) -> Field:
    """Differentiate the oblate Kuzmin–Kutuzov potential in Cartesian coordinates."""
    scales = np.array([b * b, b * b, a * a])

    def field(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        squared = q * q
        cross = np.sqrt((a * b) ** 2 + squared @ scales)
        d = np.sqrt(squared.sum(axis=1) + a * a + b * b + 2 * cross)
        if np.any(d == 0):
            raise ValueError("The point mass is singular at the origin.")
        gradient = q if a == 0 else q * (1 + scales / cross[:, None])
        return -mu / d, (-mu / d**3)[:, None] * gradient

    return field


def _field_values(field: Field, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bound the working arrays for the NumPy backend, including large comparison samples."""
    if 0 < len(flat) <= 4096:
        return field(flat)
    phi, acc = np.empty(len(flat)), np.empty_like(flat)
    for start in range(0, len(flat), 4096):
        block = slice(start, start + 4096)
        phi[block], acc[block] = field(flat[block])
    return phi, acc


def _combine_fields(fields: list[ResolvedField]) -> ResolvedField:
    """Sum fresh arrays from independently compiled components in input order."""
    if len(fields) == 1:
        return fields[0]

    def total(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi, acc = fields[0](points)
        for field in fields[1:]:
            p, a = field(points)
            phi += p
            acc += a
        return phi, acc

    return ResolvedField(total, tuple(name for part in fields for name in part.component_backends))


def _decode_quality(payload: bytes) -> dict[str, Any]:
    """Accept only portable scalar, sequence, mapping and numeric array tags."""

    def checked(record: dict[str, Any]) -> dict[str, Any]:
        if "__kind" in record and record["__kind"] not in (
            "none",
            "bool",
            "str",
            "int",
            "float",
            "np_scalar",
            "dict",
            "seq",
            "array",
        ):
            raise ValueError("Unexpected potential quality data type.")
        return record

    try:
        encoded = json.loads(payload, object_hook=checked)
        report = ValueCodec(portable_only=True).decode(encoded)
    except (TypeError, KeyError, AttributeError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid potential quality payload.") from exc
    if not isinstance(report, dict):
        raise ValueError("Expected a potential quality mapping.")
    return report


class PotentialModel(Measurement):
    """Detached gravitational potential with one or more additive mass components.

    Attributes
    ----------
    components : tuple of dict
        Coefficients and sampling parameters in kpc, Msol and km/s. Each component
        retains its input mass and count. Treat these arrays as read-only.
    gravity : float
        Gravitational constant in kpc (km/s)² per Msol.

    quality : dict, optional
        Adaptive fits record the reference, regions, budgets, candidate errors,
        source partitions and selection. Addition creates a new field without
        a joint accuracy measurement.

    See Also
    --------
    fit_adaptive_potential : Select a field using named target samples.
    fit_potential : Fit a spherical expansion to a selected snapshot.
    fit_cylindrical_potential : Sample a softened field on a cylindrical grid.

    Notes
    -----
    Use the input frame for all components and targets. Addition assumes disjoint
    mass budgets. The model retains no particles or links to the source simulation.
    The zero of potential is at infinity. A disk grid restricts the whole
    composite to its interpolation domain.

    Examples
    --------
    >>> from pynbodyext.properties import fit_potential
    >>> model = fit_potential([[2, 0, 0]], [1e9], scale_radius=1, nmax=0, lmax=0)
    >>> assert float(model.potential([0, 0, 0])) < 0
    """

    if TYPE_CHECKING:
        components: tuple[dict[str, Any], ...]
        gravity: float
        quality: dict[str, Any]

    def _field(self, backend: str = "auto") -> ResolvedField:
        if (
            set(self) not in ({"gravity", "components"}, {"gravity", "components", "quality"})
            or not isinstance(self["components"], tuple)
            or not self["components"]
        ):
            raise ValueError("Invalid potential model.")
        gravity = _positive(self["gravity"], "gravity")
        fields = [_compile(c, gravity, backend) for c in self["components"]]
        return _combine_fields(fields)

    def __add__(self, other: "PotentialModel") -> "PotentialModel":
        if not isinstance(other, PotentialModel):
            return NotImplemented
        if self["gravity"] != other["gravity"]:
            raise ValueError("Components require the same gravitational constant.")
        return PotentialModel(gravity=self["gravity"], components=self["components"] + other["components"])

    def axisymmetric(self, axis: Any = (0, 0, 1)) -> "PotentialModel":
        """Average over azimuth and reflect about the chosen equator.

        Parameters
        ----------
        axis : array-like, default (0, 0, 1)
            Directed pole in the original physical frame.

        Returns
        -------
        PotentialModel
            Independent reference field in coordinates with this pole along z.
            Rotate targets with the same alignment basis.

        Notes
        -----
        Project even multipoles analytically. A cylindrical grid must already
        be aligned and have mirrored height knots. An oblate analytic potential
        must also be aligned. Averaging discards torques about the chosen axis.
        A fit decision belongs to the original field. Validate it before
        projection and leave it off the returned potential.

        Examples
        --------
        >>> from pynbodyext.properties import fit_potential
        >>> field = fit_potential([[1, 0, 0]], [1e9])
        >>> average = field.axisymmetric([1, 1, 1])
        >>> assert average.acceleration([1, 0, 0])[1] == 0
        """
        self._field()
        if "quality" in self:
            self.check_quality()
        pole = alignment_basis(axis)[0]
        components = deepcopy(self.components)
        for part in components:
            if part["kind"] == "scf":
                part["coefficients"] = _scf.zonal_average(part["coefficients"], pole)
                part["symmetry"] = "axisymmetric_even"
                continue
            if part["kind"] == "isochrone" and part["vertical_scale"] == part["scale_radius"]:
                continue
            if np.hypot(*pole[:2]) > 1e-12:
                raise ValueError("Use an aligned field or fit the model in the desired plane.")
            if part["kind"] == "cylindrical":
                z = part["heights"]
                if not np.allclose(z, -z[::-1], rtol=1e-12, atol=1e-14):
                    raise ValueError("Averaging requires mirrored height knots.")
                c = part["coefficients"][:, :, :1]
                part["coefficients"] = (c + c[:, ::-1]) / 2
        return PotentialModel(gravity=self.gravity, components=components)

    def compile(self, *, backend: str = "auto") -> "_CompiledPotential":
        """Prepare an independent evaluator for many calls without refitting.

        Parameters
        ----------
        backend : {"auto", "native", "numpy"}, default "auto"
            Use the accelerated kernels when available, require them, or
            explicitly use the array implementation.

        Returns
        -------
        callable
            Accepts the same positions and returns the same potential and
            acceleration as evaluate. Prepared weights are independent of
            later edits to the source arrays. Integration preserves the
            checked fit and the sample envelope. Inspect backend and
            component_backends for the resolved evaluators. For action quadrature
            specify the numerical method explicitly.
        """
        return _CompiledPotential(self, backend=backend)

    def evaluate(self, positions: Any) -> tuple[SimArray, SimArray]:
        """Return potential and acceleration at Cartesian positions of shape (..., 3) in kpc.

        Returns
        -------
        tuple of SimArray
            Specific potential in (km/s)² with the leading shape and acceleration
            in (km/s)²/kpc with the input shape.
        """
        return self._evaluate(self._field(), positions)

    @staticmethod
    def _evaluate(field: Field, positions: Any) -> tuple[SimArray, SimArray]:
        points = vectors(positions, "kpc", "positions")
        flat = points.reshape(-1, 3)
        phi, acc = _field_values(field, flat)
        if not (np.isfinite(phi).all() and np.isfinite(acc).all()):
            raise ValueError("Non-finite potential or acceleration.")
        return SimArray(phi.reshape(points.shape[:-1]), ENERGY), SimArray(acc.reshape(points.shape), ACCELERATION)

    def potential(self, positions: Any) -> SimArray:
        """Return specific potential in (km/s)² at positions (..., 3) in kpc."""
        return self.evaluate(positions)[0]

    def acceleration(self, positions: Any) -> SimArray:
        """Return the negative potential gradient in (km/s)²/kpc at positions (..., 3) in kpc."""
        return self.evaluate(positions)[1]

    def hessian(self, positions: Any, *, step: Any) -> SimArray:
        """Return the symmetric Hessian of Phi in (km/s)²/kpc² using a kpc step.

        Use a fourth-order Cartesian stencil of the compiled analytic force.
        Compare two step sizes before interpreting small eigenvalues. Refuse
        stencils across the cusp, unresolved higher harmonics on the axis and
        points outside a bounded spline.
        """
        xyz = vectors(positions, "kpc", "positions")
        dx = scalar_in_units(step, "kpc", "step")
        return SimArray(self._hessian(self._field(), xyz, dx), TIDAL)

    def _hessian(self, field: Field, xyz: np.ndarray, dx: float) -> np.ndarray:
        points = xyz.reshape(-1, 3)
        if dx <= 0:
            raise ValueError("Use a positive step.")
        for c in self.components:
            if c.get("basis") == "hernquist" and (np.linalg.norm(points, axis=1) <= 2 * dx).any():
                raise ValueError("Derivative stencil reaches a central cusp. Reduce step or move the target.")
            if c["kind"] == "cylindrical" and c["coefficients"].shape[-1] > 5:
                if (np.hypot(points[:, 0], points[:, 1]) <= 2 * dx).any():
                    raise ValueError(
                        "Higher cylindrical modes can lack an axial Hessian. Reduce step or move the target."
                    )
        h, _ = derivatives(field, points, np.full(len(points), dx), scalar_check=False)
        return ((h + h.transpose(0, 2, 1)) * 0.5).reshape(*xyz.shape, 3)

    def tidal_tensor(self, positions: Any, *, step: Any) -> SimArray:
        """Return the acceleration Jacobian, minus the potential Hessian, in (km/s)²/kpc²."""
        return -self.hessian(positions, step=step)

    def tidal_diagnostics(self, positions: Any, *, step: Any) -> dict[str, Any]:
        """Measure tidal eigenvalues, Poisson density and relative step sensitivity.

        Evaluate the symmetric acceleration Jacobian at Cartesian kpc positions
        with the specified kpc step and twice that step. Return ascending
        eigenvalues in (km/s)²/kpc², with positive values for stretching,
        and density in Msol/kpc³. For adaptive fields, stencil_in_sample_bounds
        tests the centre and every offset of both stencils. A step test alone
        cannot validate the fit.
        """
        xyz = vectors(positions, "kpc", "positions")
        dx = scalar_in_units(step, "kpc", "step")
        field = self._field()
        fine = -self._hessian(field, xyz, dx)
        coarse = -self._hessian(field, xyz, 2 * dx)
        delta = np.linalg.norm(fine - coarse, axis=(-2, -1))
        size = np.linalg.norm(fine, axis=(-2, -1))
        check = self.quality_summary(xyz)
        if check:
            bounds = check["potential_quality"]["sample_bounds_kpc"]
            inside = check["in_sample_bounds"].copy()
            for direction in np.eye(3):
                for distance in (-4, -2, -1, 1, 2, 4):
                    inside &= inside_sample(xyz + distance * dx * direction, bounds)
            check["stencil_in_sample_bounds"] = inside
        return {
            "positions": SimArray(xyz.copy(), "kpc"),
            "step": SimArray(dx, "kpc"),
            "tensor": SimArray(fine, TIDAL),
            "eigenvalues": SimArray(np.linalg.eigvalsh(fine), TIDAL),
            "density": SimArray(-np.trace(fine, axis1=-2, axis2=-1) / (4 * np.pi * self.gravity), DENSITY),
            "step_error": np.divide(delta, size, where=size > 0, out=np.full_like(size, np.nan)),
            **check,
        }

    def integrate(self, position: Any, velocity: Any = None, *, dt: Any, steps: int, **options: Any) -> OrbitTrack:
        """Integrate selected tracers or kpc and km/s vectors with integrate_orbit options."""
        return integrate_orbit(self, position, velocity, dt=dt, steps=steps, **options)

    def _field_id(self) -> str:
        """Bind numerical decisions to one field, independently of compiled state."""
        return ValueCodec(portable_only=True).content_hash((float(self.gravity), self.components))

    def check_quality(self) -> None:
        """Reject missing or stale adaptive decisions before storing or screening the field."""
        q = self.get("quality")
        if not isinstance(q, dict) or q.get("version") != 1 or q.get("field_id") != self._field_id():
            raise ValueError("Missing or stale potential quality record.")
        try:
            selected = q["candidates"][q["selected"]]
            valid = (
                q["selection"]["passed"]
                and q["reference"]["passed"] is not False
                and (q["validation"] is None or q["validation"]["passed"])
            )
            if (
                not isinstance(q["passed"], bool)
                or q["passed"] != valid
                or selected["passed"] != q["selection"]["passed"]
                or selected["index"] != q["selected"]
                or len(q["source"]) != len(self.components)
                or q["goal"] not in ("particles", "smooth")
            ):
                raise ValueError("Inconsistent potential quality decision.")
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Incomplete potential quality record.") from exc

    def quality_summary(self, positions: Any = None) -> dict[str, Any]:
        """Attach the recorded decision and a coarse sample envelope to new targets.

        Cartesian positions in physical kpc are compared with the measured
        radial and height extrema. Passing this necessary condition gives no
        local accuracy guarantee. Fixed fields have no recorded decision.
        Omit positions to prepare just the decision and bounds for reuse.
        """
        if "quality" not in self:
            return {}
        self.check_quality()
        q = self.quality
        tested = q["validation"] or q["selection"]
        groups = tuple(tested["regions"].values())
        lo = min(g["radius_kpc"][0] for g in groups)
        hi = max(g["radius_kpc"][1] for g in groups)
        low_z = min(g["height_kpc"][0] for g in groups)
        high_z = max(g["height_kpc"][1] for g in groups)
        max_r = max(g["cylindrical_kpc"][1] for g in groups)
        bounds = (lo, hi, max_r, low_z, high_z)
        summary = {k: q[k] for k in ("field_id", "frame", "goal", "passed", "selected")}
        # The same coefficients and worst error can satisfy different budgets.
        # Carry the settings through detached tracks without retaining projections.
        settings = {name: {k: v for k, v in part.items() if k != "statistics"} for name, part in q["source"].items()}
        limits = (q["selection"]["limits"], q["validation"] and q["validation"]["limits"])
        summary.update(
            fit_settings_id=ValueCodec(portable_only=True).content_hash((q["goal"], q["options"], settings, limits)),
            selection_passed=q["selection"]["passed"],
            reference_passed=q["reference"]["passed"],
            validation_passed=None if q["validation"] is None else q["validation"]["passed"],
            score=tested["score"],
            sample_bounds_kpc=bounds,
        )
        if positions is None:
            return {"potential_quality": summary}
        points = vectors(positions, "kpc", "positions")
        return {"potential_quality": summary, "in_sample_bounds": inside_sample(points, bounds)}

    def coefficient_difference(self, other: "PotentialModel") -> tuple[np.ndarray, ...]:
        """Return other minus self in the same basis and declared frame.

        Compare raw SCF coefficients in Msol before any shrinkage. Compare
        cylindrical potential amplitudes in (km/s)² on identical knots with
        a common angular sampling and force law. Check mass selection and
        centring independently. Matching labels cannot prove alignment.
        """
        self.check_quality()
        other.check_quality()
        qa, qb = self.quality, other.quality
        if qa["frame"] != qb["frame"] or self.gravity != other.gravity:
            raise ValueError("Compare coefficients only in a common frame and units.")
        if set(qa["source"]) != set(qb["source"]):
            raise ValueError("Compare matching source components.")
        delta = []
        for key, a, b in zip(sorted(qa["source"]), self.components, other.components, strict=True):
            if (
                a.keys() != b.keys()
                or a["coefficients"].shape != b["coefficients"].shape
                or any(not np.array_equal(a[k], b[k]) for k in a if k not in ("coefficients", "count", "mass"))
            ):
                raise ValueError("Use a fixed basis, scale, symmetry, orders and grid across snapshots.")
            sa, sb = qa["source"][key], qb["source"][key]
            if sa["settings"]["kind"] != sb["settings"]["kind"]:
                raise ValueError("Use a common basis and coefficient construction across snapshots.")
            if sa["selection"] != sb["selection"] or sa["weight"] != sb["weight"]:
                raise ValueError("Compare matching source selections and weights.")
            if a["kind"] == "cylindrical" and qa["options"]["multipole_order"] != qb["options"]["multipole_order"]:
                raise ValueError("Use matching grid solver settings.")
            raw_a = a["coefficients"] if sa["statistics"] is None else sa["statistics"]["raw"]
            raw_b = b["coefficients"] if sb["statistics"] is None else sb["statistics"]["raw"]
            delta.append(raw_b - raw_a)
        return tuple(delta)

    def save(self, path: str | Path) -> None:
        """Create a new versioned coefficient archive at path, refusing to overwrite files."""
        self._field()
        payload = None
        if "quality" in self:
            self.check_quality()
            payload = json.dumps(
                ValueCodec(portable_only=True).encode(self.quality), separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        write_model(path, self["gravity"], self["components"], payload)

    @classmethod
    def load(cls, path: str | Path) -> "PotentialModel":
        """Validate and load coefficients from a numerical archive without the original snapshot."""
        gravity, components, payload = read_model(path)
        model = cls(gravity=gravity, components=components)
        model._field()
        if payload is not None:
            model["quality"] = _decode_quality(payload)
            model.check_quality()
        return model


class _CompiledPotential(PreparedOrbitField):
    """Unit-aware callable with the model's checked fit and support at compilation."""

    def __init__(self, model: PotentialModel, *, backend: str) -> None:
        self._model = deepcopy(model)
        super().__init__(self._model, backend=backend)

    def source_model(self) -> PotentialModel:
        """Return independent coefficients for symmetry and domain checks."""
        return deepcopy(self._model)

    def __call__(self, positions: Any) -> tuple[SimArray, SimArray]:
        """Evaluate specific potential and acceleration in the frozen model's frame."""
        return PotentialModel._evaluate(self.evaluate, positions)


def isochrone_potential(mass: Any, scale_radius: Any, *, vertical_scale: Any = None) -> PotentialModel:
    """Construct a spherical isochrone or its separable oblate extension.

    Parameters
    ----------
    mass : mass
        Positive total mass in Msol.
    scale_radius : length
        Equatorial scale a in kpc. Zero gives a singular point mass.
    vertical_scale : length, optional
        Polar scale b in kpc. Defaults to a. Specify 0 < b < a for flattening.

    Returns
    -------
    PotentialModel
        A finite-mass field with zero potential at infinity and symmetry axis z.

    See Also
    --------
    fit_potential : Fit an expansion from particle masses.

    Notes
    -----
    The potential is -GM divided by the square root of
    R² + z² + a² + b² + 2 sqrt(a² b² + b² R² + a² z²). Its prolate
    focal distance is sqrt(a² - b²). At equal scales the denominator
    becomes a + sqrt(r² + a²).

    References
    ----------
    Kuzmin & Kutuzov (1962), Bull. Abastumani Astrophys. Obs. 27, 82.

    Examples
    --------
    >>> from pynbodyext.properties import isochrone_potential
    >>> model = isochrone_potential(1e11, 3, vertical_scale=1)
    >>> assert model.acceleration([8, 0, 0])[0] < 0
    """
    a = scalar_in_units(scale_radius, "kpc", "scale_radius")
    b = a if vertical_scale is None else scalar_in_units(vertical_scale, "kpc", "vertical_scale")
    component = {
        "kind": "isochrone",
        "mass": scalar_in_units(mass, "Msol", "mass"),
        "scale_radius": a,
        "vertical_scale": b,
    }
    model = PotentialModel(gravity=GRAVITY, components=(component,))
    model._field()
    return model


def fit_potential(
    positions: Any,
    masses: Any = None,
    *,
    scale_radius: Any = None,
    basis: str = "hernquist",
    nmax: int = 8,
    lmax: int = 4,
    symmetry: str = "none",
) -> PotentialModel:
    """Fit a spherical potential expansion to a centred snapshot or mass samples.

    Parameters
    ----------
    positions : snapshot or array-like
        Selected particles with pos and mass, or Cartesian positions (N, 3) in kpc.
        Supply a centred and unwrapped frame. Input coordinates are left unchanged.
    masses : array-like, optional
        Nonnegative masses (N,) in Msol. Omit when passing a snapshot.
    scale_radius : length, optional
        Positive radial scale in kpc. By default match the selected half-mass
        radius. Supply it explicitly if the median radius vanishes.
    basis : {"hernquist", "plummer"}, default "hernquist"
        Radial basis with a central density cusp or a finite-density core.
    nmax : int, default 8
        Inclusive radial order from 0 to 64.
    lmax : int, default 4
        Inclusive spherical harmonic degree from 0 to 16.
    symmetry : {"none", "axisymmetric", "axisymmetric_even", "triaxial"}, default "none"
        Retain all modes, only m=0 about z, only m=0 of even degree, or
        only modes invariant under reflection across each coordinate plane.

    Returns
    -------
    PotentialModel
        A detached model with real mass coefficients of shape (nmax+1, (lmax+1)²).

    See Also
    --------
    PotentialExpansion : Fit the selected snapshot in a calculator graph.
    fit_cylindrical_potential : Resolve a flat component with a meridional grid.

    Notes
    -----
    The zeroth potential is -G M/(r+a) or -G M/sqrt(r²+a²). Its coefficient
    can differ from the selected mass. Higher orders fit spatial fluctuations
    including particle noise. The monopole cusp at exactly zero uses the
    symmetric derivative, retaining the regular dipole acceleration. Neither
    basis applies particle softening.

    References
    ----------
    Hernquist & Ostriker (1992), ApJ 386, 375, section 2.
    Clutton-Brock (1973), MNRAS 162, 51.

    Examples
    --------
    >>> from pynbodyext.properties import fit_potential
    >>> model = fit_potential([[2, 0, 0]], [1e9], nmax=0, lmax=0, scale_radius=1)
    >>> assert model.acceleration([1, 0, 0])[0] < 0
    """
    nmax, lmax = _scf.orders(nmax, lmax, symmetry, basis)
    xyz, mass, context = _sources(positions, masses)
    if scale_radius is None:
        median = weighted_percentiles(np.linalg.norm(xyz, axis=1), mass, 50, method="inverted_cdf")
        scale_radius = matched_scale(float(median), basis)
    scale = _positive(scalar_in_units(scale_radius, "kpc", "scale_radius", **context), "scale_radius")
    coefficients = _scf.project(xyz, mass, scale, nmax, lmax, symmetry, basis)
    component = {
        "kind": "scf",
        "basis": basis,
        "scale_radius": scale,
        "symmetry": symmetry,
        "coefficients": coefficients,
        "mass": float(mass.sum()),
        "count": len(xyz),
    }
    return PotentialModel(gravity=GRAVITY, components=(component,))


def _particle_solver(
    xyz: np.ndarray, mass: np.ndarray, softening: float | np.ndarray, kernel: str, *, multipole_order: int = 3
) -> Any:
    check_kernel(kernel)
    from pynbodyext.gravity import GRAVITY_NATIVE_AVAILABLE

    if not GRAVITY_NATIVE_AVAILABLE:
        raise ImportError("Sampling particle potentials requires the native gravity solver.")
    from pynbodyext.gravity import Gravity, KernelKind

    kind = KernelKind.Plummer if kernel == "plummer" else KernelKind.Spline
    return Gravity(xyz, mass, softening=softening, kernel=kind, multipole_order=multipole_order)


def direct_field(
    positions: Any, masses: Any = None, *, softening: Any, kernel: str = "plummer", threads: int = 0
) -> Callable[[Any], tuple[SimArray, SimArray]]:
    """Build a physical reference field by summing softened sources directly.

    Parameters
    ----------
    positions : snapshot or array-like
        Centred particle selection or Cartesian positions (N, 3) in kpc.
    masses : array-like, optional
        Nonnegative masses (N,) in Msol. Omit for a snapshot.
    softening : length or array-like
        Positive length in kpc, shared or one per source. For the cubic
        spline this is the full support radius.
    kernel : {"plummer", "spline"}, default "plummer"
        Softening law. The spline has a Newtonian exterior.
    threads : int, default 0
        Number of workers. Zero uses available workers.

    Returns
    -------
    callable
        Accepts targets (..., 3) in kpc. Returns specific potential in
        (km/s)² and acceleration in (km/s)²/kpc as unit-bearing arrays.

    See Also
    --------
    fit_potential : Reconstruct a smooth field on the same mass selection.
    integrate_orbit : Check a short orbit with this reference field.

    Notes
    -----
    Requires native gravity. Copies the physical source arrays once. Each
    target is an external test particle, including coincident targets.
    Runtime scales with the product of source and target counts.
    Orbit libraries identify the physical sources and kernel automatically.

    Examples
    --------
    >>> from pynbodyext.properties import direct_field
    >>> reference = direct_field([[0, 0, 0]], [1e9], softening=0.25, threads=1)
    >>> phi, acc = reference([2, 0, 0])
    >>> assert phi < 0 and acc[0] < 0
    """
    return _fixed_field(positions, masses, softening, kernel, "direct", threads, {}, positive=True)


def particle_field(
    positions: Any,
    masses: Any = None,
    *,
    method: str = "tree",
    softening: Any = 0.0,
    kernel: str = "plummer",
    threads: int = 0,
    **options: Any,
) -> Callable[[Any], tuple[SimArray, SimArray]]:
    """Prepare one stationary particle field for test points and orbit integration.

    Parameters
    ----------
    positions : snapshot or array-like
        Particle selection or positions (N, 3) in physical kpc.
    masses : array-like, optional
        Nonnegative masses in Msol. Omit when passing a snapshot.
    method : str, default "tree"
        Gravity method for fixed sources. Periodic methods require box_size.
    softening : length or array-like, default 0
        Common nonnegative length in kpc or one per source.
    kernel : {"plummer", "spline"}, default "plummer"
        The spline uses a full support radius.
    threads : int, default 0
        Native worker count. Zero inherits the runtime setting.
    **options
        Gravity.prepare options. Use physical lengths in kpc. A bare FMM
        atol is in (km/s)²/kpc on this physical interface.

    Returns
    -------
    callable
        For targets (..., 3) in kpc return potential in (km/s)² and
        acceleration in (km/s)²/kpc.

    See Also
    --------
    direct_field : Check the isolated force on a small reference sample.
    fit_potential : Fit a smooth representation of the same mass selection.
    integrate_orbit : Follow a test particle in the prepared field.

    Notes
    -----
    The native solver copies the sources once. Target points never exclude
    source rows. Use positive softening for possible coincidences. The field
    is static in physical coordinates, even for cosmological input.
    Periodic methods repeat exactly the supplied distribution. A cutout
    cannot recover a missing external field. With assignment="pcs",
    gradient="potential" differentiates the interpolated mesh potential.
    This is useful for static orbits. Check spatial convergence as well
    as the time step. The default mesh gradient retains pair antisymmetry.
    Orbit libraries identify the physical sources and solver configuration
    automatically. For batch-independent FMM probes use block_size=1.
    The returned field flags a possible dependence on the other targets
    with batch_dependent. Action integrals require independent probes.

    Examples
    --------
    >>> from pynbodyext.properties import particle_field
    >>> f = particle_field([[0, 0, 0]], [1e9], method="fmm", softening=0.2)
    >>> phi, acc = f([1, 0, 0])
    >>> assert phi < 0 and acc[0] < 0
    """
    return _fixed_field(positions, masses, softening, kernel, method, threads, options, positive=False)


class _ParticleField:
    """Prepared physical field. Compute its orbit identity only on demand."""

    def __init__(self, field: Any):
        self._field = field

    def _evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = self._field.evaluate(points)
        return GRAVITY * values.potential, GRAVITY * values.acceleration

    def __call__(self, targets: Any) -> tuple[SimArray, SimArray]:
        return PotentialModel._evaluate(self._evaluate, targets)

    @property
    def batch_dependent(self) -> bool:
        """Can other probes change the local expansion used at this point?"""
        field = self._field
        return bool(field.method in FMM and field.theta > 0 and field.block_size != 1)

    @cached_property
    def identity(self) -> tuple[Any, ...]:
        # Hash normalized source buffers once, without expanding a million
        # coordinates into the orbit library or an intermediate JSON string.
        gravity = self._field.gravity
        columns = tuple(
            None if a is None else (a.shape, a.dtype.str, hashlib.sha256(np.ascontiguousarray(a).data).hexdigest())
            for a in (gravity.pos, gravity.mass, gravity.softening)
        )
        # Keep block_size because it can change local FMM expansions. A
        # machine's worker ceiling and transient allocations are incidental.
        runtime = {"threads", "requested_threads", "fft_workers", "mesh_peak_estimate"}
        settings = {k: v for k, v in self._field.diagnostics.items() if k not in runtime}
        return GRAVITY, settings, columns


def _fixed_field(
    positions: Any,
    masses: Any,
    softening: Any,
    kernel: str,
    method: str,
    threads: int,
    options: dict[str, Any],
    *,
    positive: bool,
) -> Callable[[Any], tuple[SimArray, SimArray]]:
    xyz, mass, context = _sources(positions, masses)
    threads = as_integer(threads, "threads", 0)
    eps: float | np.ndarray
    if np.ndim(softening) == 0:
        eps = scalar_in_units(softening, "kpc", "softening", **context)
    else:
        eps = physical(softening, "kpc", "softening", context)
        if eps.shape != mass.shape:
            raise ValueError("Supply one softening length per source.")
    if np.any(eps < 0) or (positive and np.any(eps == 0)):
        raise ValueError("Supply positive softening for direct_field and nonnegative lengths for particle_field.")
    for key in ("box_size", "split_scale", "cutoff"):
        if options.get(key) is not None:
            options[key] = scalar_in_units(options[key], "kpc", key, **context)
    if options.get("origin") is not None:
        options["origin"] = physical(options["origin"], "kpc", "origin", context)
    if options.get("atol") is not None:
        options["atol"] = scalar_in_units(options["atol"], ACCELERATION, "atol", **context) / GRAVITY
    solver = _particle_solver(xyz, mass, eps, kernel)
    patch = options.get("refinement")
    if patch is not None:
        from pynbodyext.gravity import MeshRefinement

        if not isinstance(patch, MeshRefinement):
            raise TypeError("refinement must be a MeshRefinement.")
        options["refinement"] = MeshRefinement(
            physical(patch.centre, "kpc", "refinement centre", context),
            scalar_in_units(patch.width, "kpc", "refinement width", **context),
            patch.mesh,
        )
    return _ParticleField(solver.prepare(method, threads=threads, **options))


def fit_cylindrical_potential(
    positions: Any,
    masses: Any = None,
    *,
    radii: Any,
    heights: Any,
    softening: Any,
    kernel: str = "plummer",
    mmax: int = 4,
    nphi: int = 32,
    method: str | None = None,
    theta: float | None = None,
    multipole_order: int = 3,
    threads: int = 0,
) -> PotentialModel:
    """Fit azimuthal harmonics of a softened disk potential on a cylindrical grid.

    Parameters
    ----------
    positions : snapshot or array-like
        Centred selection with pos and mass, or Cartesian positions (N, 3)
        in kpc. Align the disk with xy.
    masses : array-like, optional
        Nonnegative masses (N,) in Msol for array input.
    radii : array-like
        Increasing kpc knots starting at zero, at least four.
    heights : array-like
        Increasing kpc knots spanning both sides of zero, at least four.
    softening : length
        Common positive length in kpc for the gravity samples. For the cubic
        spline this is the full support radius.
    kernel : {"plummer", "spline"}, default "plummer"
        Softening law for the particles, independent of grid interpolation.
    mmax : int, default 4
        Highest retained azimuthal order, from 0 through 128.
    nphi : int, default 32
        Number of uniform angles per ring, greater than twice mmax.
    method : {"direct", "tree", "fmm"}, optional
        Isolated particle sampler. By default use direct at zero opening
        angle and tree at positive angles.
    theta : float, optional
        Opening angle. Defaults to 0.5 for an explicit tree or fmm and
        zero otherwise. Zero opens all cells.
    multipole_order : int, default 3
        Derivative order for the tree (0–5) or FMM (2–5).
    threads : int, default 0
        Worker count for gravity sampling. Zero uses the available workers.

    Returns
    -------
    PotentialModel
        Potential in (km/s)² stored as mean and cosine/sine pairs at each knot.

    See Also
    --------
    fit_potential : Fit a spherical component for the same coordinate frame.

    Notes
    -----
    Fitting requires the native gravity solver. Evaluation uses analytic
    derivatives of a bicubic spline and refuses extrapolation. Resolve
    spatial gradients with the knot spacing and check angular aliasing
    by increasing nphi at fixed mmax.

    Examples
    --------
    >>> from pynbodyext.properties import fit_cylindrical_potential
    >>> disk = fit_cylindrical_potential(
    ...     [[0, 0, 0]], [1e9], radii=[0, 1, 2, 3], heights=[-2, -1, 0, 1, 2], softening=1, mmax=0, threads=1
    ... )
    >>> assert disk.acceleration([2, 0, 0])[0] < 0
    """
    xyz, mass, context = _sources(positions, masses)
    implicit = method is None and multipole_order == 3
    method, theta, multipole_order = _cylindrical.sampling(method, theta, multipole_order)
    r, z, eps, mmax, nphi, theta, threads = _cylindrical.settings(
        radii, heights, softening, mmax, nphi, theta, threads, context
    )
    solver = _particle_solver(xyz, mass, eps, kernel, multipole_order=multipole_order)
    samples = _cylindrical.sample(solver, r, z, nphi, theta, threads, method=method)
    table = _cylindrical.modes(samples, mmax)
    if not np.isfinite(table).all():
        raise ValueError("Non-finite cylindrical potential samples.")
    component = {
        "kind": "cylindrical",
        "radii": r,
        "heights": z,
        "softening": eps,
        "kernel": kernel,
        "nphi": nphi,
        "theta": theta,
        "coefficients": table,
        "mass": float(mass.sum()),
        "count": len(xyz),
    }
    if not implicit:
        component.update(method=method, multipole_order=multipole_order)
    return PotentialModel(gravity=GRAVITY, components=(component,))
