"""Detached one-dimensional curves and named sets of aligned columns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin_angle annotation
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util.arrays import grid_context, physical_quantity

from ._bars import _thresholds, bar_structure
from ._values import linear_fit
from .extensions import BinQuery, decode_key, encode_key, query_name

T = TypeVar("T")


def _detach(values: Any) -> SimArray:
    array = SimArray(np.array(values, copy=True), getattr(values, "units", None))
    array.flags.writeable = False
    return array


class ProfileData(Measurement):
    """Detached coordinates and measured columns for a one-dimensional profile.

    Attributes
    ----------
    x : SimArray
        Midpoint of each interval in axis units.
    lower : SimArray
        Lower boundary of each interval.
    upper : SimArray
        Upper boundary of each interval.
    columns : dict of SimArray
        Named unit-bearing scalar curves on the same axis.
    axis : str or None
        Physical coordinate name for a string field.
    provenance : dict
        Measurement metadata by column name.
    context : dict
        Saved cosmological unit conversion factors.
    y : SimArray
        Only column, available when exactly one was selected.
    valid : ndarray of bool
        Finite coordinate and value pairs for a single curve.
    gaps : ndarray of bool
        Whether adjacent intervals fail to touch.

    See Also
    --------
    Field1D : Select a measured curve from a grid.

    Notes
    -----
    Detaching from a measured field copies coordinates and values into read-only
    arrays. A single curve supports y and valid. With several aligned columns
    choose one explicitly from columns. Separate lower and upper boundaries
    preserve gaps that centres alone cannot reveal.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import ProfileData, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> profile = grid["mass.sum"].profile
    >>> assert isinstance(profile, ProfileData)
    >>> np.testing.assert_allclose(profile.x, [0.5, 1.5])
    >>> np.testing.assert_allclose(profile.y.in_units("Msol"), [4, 5])
    >>> assert profile.valid.all() and not profile.gaps.any()
    """

    x: SimArray
    lower: SimArray
    upper: SimArray
    columns: dict[str, SimArray]
    axis: str | None
    provenance: dict[str, dict[str, Any]]
    context: dict[str, float]

    @classmethod
    def from_columns(cls, grid: Any, columns: dict[str, Any]) -> ProfileData:
        """Detach aligned scalar columns, axis geometry and provenance from one 1-D grid."""
        if grid.ndim != 1 or not columns:
            raise ValueError("A profile requires a 1-D grid with at least one column")
        if any(field.shape != grid.shape_bins or field.bins is not grid for field in columns.values()):
            raise ValueError("All columns must be scalar fields of the same 1-D grid")
        axis = grid.axes[0]
        return cls(
            x=_detach(axis.centers),
            lower=_detach(axis.mins),
            upper=_detach(axis.maxs),
            axis=axis.prop if isinstance(axis.prop, str) else None,
            context=grid_context(grid),
            columns={key: _detach(field) for key, field in columns.items()},
            provenance={key: dict(field.provenance) for key, field in columns.items()},
        )

    @property
    def y(self) -> SimArray:
        """Return the sole ordinate array or reject a profile containing multiple curves."""
        if len(self.columns) != 1:
            raise ValueError("Select one curve for this operation")
        return next(iter(self.columns.values()))

    @property
    def valid(self) -> np.ndarray:
        """Mark samples with finite centre and ordinate values on a single curve."""
        return np.isfinite(self.x) & np.isfinite(self.y)

    @property
    def gaps(self) -> np.ndarray:
        """Flag adjacent bins whose upper and following lower boundaries differ."""
        return np.asarray(self.upper[:-1]) != np.asarray(self.lower[1:])

    @property
    def post(self) -> PostNamespace:
        """Access registered profile operations bound to these measured columns."""
        return PostNamespace(ProfilePost.available, self)

    def abundance_gradient(self, fit_range_kpc: tuple[float, float] | None = None) -> AbundanceGradientResult:
        """Fit a logarithmic abundance against physical bin midpoints in kpc."""
        return self.post.abundance_gradient(fit_range_kpc=fit_range_kpc)

    def fit(self, model: str = "linear") -> FitResult:
        """Fit all finite samples with equal weights, retaining their mask."""
        return Fit(model).apply(self)


class ProfilePost(Post[ProfileData, T], Generic[T]):
    """Define a measurement on a detached one-dimensional curve or named profile columns.

    Returns
    -------
    object
        The concrete process method determines the output type. Apply to a
        ProfileData value directly or bind to a source plan.

    See Also
    --------
    ProfileData : Inspect measured columns and interval boundaries.

    Notes
    -----
    Declare required column names and compatible physical axes on a named
    subclass. The operation receives read-only array views. A single curve
    supports y and valid. Multiple requested columns are available by name.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.profiles import ProfilePost, Fit
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> op = Fit()
    >>> assert isinstance(op, ProfilePost)
    >>> fit = op.apply(grid["mass.sum"].profile)
    >>> np.testing.assert_allclose(fit.slope, 1)
    """

    family = "profile"
    axis: ClassVar[str | tuple[str, ...] | None] = None
    _columns: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(
        cls, *, requires: Sequence[str] | None = None, axis: str | tuple[str, ...] | None = None, **kwargs: Any
    ) -> None:
        if requires is not None:
            if (
                not isinstance(requires, Sequence)
                or isinstance(requires, str)
                or not all(isinstance(k, str) and k for k in requires)
            ):
                raise TypeError("requires must specify a sequence of column names")
            cls._columns = tuple(requires)
        if axis is not None:
            cls.axis = axis
        super().__init_subclass__(**kwargs)

    @property
    def requires(self) -> tuple[str, ...]:
        """List the profile column names declared by this operation."""
        return self._columns

    @classmethod
    def supports_axis(cls, axis: object) -> bool:
        """Check whether the operation accepts the supplied axis property."""
        return cls.axis is None or (axis in cls.axis if isinstance(cls.axis, tuple) else cls.axis == axis)

    def _check_axis(self, axis: object) -> None:
        if not self.supports_axis(axis):
            raise ValueError(f"{self.name} requires axis {self.axis!r}, got {axis!r}")

    def apply(self, value: ProfileData) -> T:
        """Validate the profile axis and required columns before processing read-only array views."""
        if not isinstance(value, ProfileData):
            raise TypeError("ProfilePost requires ProfileData. Use .profile on a 1-D field.")

        self._check_axis(value.axis)
        for key in self.requires:
            if key not in value.columns:
                raise ValueError(f"{self.name} requires the {key} column")

        # A portable decoder can return writable arrays. Protect all caller
        # arrays and the column mapping, including between sibling nodes.
        def readonly(array: Any) -> Any:
            view = array.view()
            view.flags.writeable = False
            return view

        snapshot = ProfileData(
            value,
            x=readonly(value.x),
            lower=readonly(value.lower),
            upper=readonly(value.upper),
            columns={k: readonly(v) for k, v in value.columns.items()},
            context=dict(value.context),
            provenance={k: dict(v) for k, v in value.provenance.items()},
        )
        return super().apply(snapshot)


class ProfilePlan(BoundPost[ProfileData]):
    """Bind a one-dimensional profile operation to its upstream calculator.

    Use the profile property of a CurveJob or select named columns from
    a one-dimensional bin plan. A detached profile retains bin geometry.

    Parameters
    ----------
    operation : str
        Registered operation identifier.
    version : int
        Operation version required for replay.
    _config : tuple
        Encoded operation settings.
    source : calculator
        Upstream calculator, supplied by keyword.

    Returns
    -------
    ProfileData
        Detached coordinates and aligned columns under .run(sim).value.

    See Also
    --------
    ProfileData : Inspect stored columns and edges.
    Fit : Fit one column after applying the validity mask.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> profile = x["mass.sum"].profile(sim)
    >>> assert profile.valid.all()
    """
    signature_name = "pynbodyext.calculate.ProfilePlan"

    @property
    def post(self) -> PostNamespace:
        """Access registered profile operations bound to this plan."""
        return PostNamespace(ProfilePost.available, self)

    def abundance_gradient(
        self, fit_range_kpc: tuple[float, float] | None = None
    ) -> BoundPost[AbundanceGradientResult]:
        """Fit a logarithmic abundance against physical bin midpoints in kpc."""
        return self.post.abundance_gradient(fit_range_kpc=fit_range_kpc)

    def fit(self, model: str = "linear") -> BoundPost[FitResult]:
        """Bind a linear fit to this profile plan for later evaluation."""
        return Fit(model)(self)


@dataclass(frozen=True)
class AsProfile(Post[Any, ProfileData], name="as_profile"):
    keys: tuple[Any, ...] = ()

    @classmethod
    def select(cls, keys: tuple[str | BinQuery[Any], ...]) -> AsProfile:
        """Encode a nonempty selection of named fields or typed queries for profile extraction."""
        if not keys:
            raise ValueError("Select one or more profile keys")
        if any(not isinstance(key, (str, BinQuery)) for key in keys):
            raise TypeError("Select columns using field names or bin queries.")
        return cls(tuple(encode_key(key) for key in keys))

    def _node_type(self) -> type[ProfilePlan]:
        return ProfilePlan

    def process(self, value: Any) -> ProfileData:
        """Read a single field's profile or assemble the selected grid columns into a profile."""
        if not self.keys:
            return value.profile
        keys = (decode_key(key) for key in self.keys)
        return ProfileData.from_columns(value, {query_name(key): value[key] for key in keys})


class AbundanceGradientResult(Measurement):
    """Unweighted logarithmic abundance slope and count of finite radial samples.

    Attributes
    ----------
    fit_count : int
        Number of finite bin midpoints and abundances included in the fit.
    gradient_dex_per_kpc : float
        Slope per physical kpc, NaN if too few points constrain it.

    See Also
    --------
    AbundanceGradient : Fit a measured log-abundance profile.

    Notes
    -----
    A one-dex change means a factor of ten in the abundance ratio. The estimate
    uses equal weights per selected bin. Check fit_count before interpreting the
    slope. The result does not supply a slope uncertainty.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Set oxygen mass fractions [0.01, 0.01, 0.1] and
    hydrogen mass fraction 0.5.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.profiles import AbundanceGradientResult
    >>> from pynbodyext.calculate import Bin1D
    >>> rings = Bin1D("rxy", edges=[0, 1, 2])
    >>> query = rings.queries.abundance("O", "H")
    >>> profile = rings(sim)[query.log_abundance].profile
    >>> fit = profile.abundance_gradient()
    >>> assert isinstance(fit, AbundanceGradientResult)
    >>> assert fit.fit_count == 2
    >>> np.testing.assert_allclose(fit.gradient_dex_per_kpc, 1)
    """

    fit_count: int
    gradient_dex_per_kpc: float


class FitResult(Measurement):
    """Report the coefficients and usable samples of a linear profile fit.

    Attributes
    ----------
    slope : SimArray
        Change in the ordinate per physical unit of the abscissa.
    intercept : SimArray
        Ordinate at zero in physical ordinate units.
    mask : ndarray of bool
        Finite input pairs, in profile order.
    status : str
        "ok" for a finite slope, "insufficient_data" otherwise.

    See Also
    --------
    Fit : Fit a single detached column with equal weights.

    Notes
    -----
    The predicted ordinate is slope * x + intercept. The mask records
    the input pairs even when the coefficients are undefined.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> fit = x["mass.sum"].profile.fit()(sim)
    >>> assert fit.status == "ok" and fit.mask.sum() == 3
    """
    slope: SimArray
    intercept: SimArray
    mask: np.ndarray
    status: str


@dataclass(frozen=True)
class Fit(ProfilePost[FitResult], name="fit"):
    """Fit one detached real-valued profile with equal weights at finite bin centres.

    Select one curve. The fit uses the current bin centres, with no interpolation
    through missing samples or weighting by bin width.

    Parameters
    ----------
    model : str, optional
        Only "linear" is supported.

    Returns
    -------
    FitResult
        Slope, intercept, validity mask and status, from apply(profile) or a bound plan.

    See Also
    --------
    ProfilePlan : Attach a fit to a selected field before evaluation.
    FitResult : Inspect status before using the fitted coefficients.

    Notes
    -----
    For valid coordinates x and y, a = sum((x-x̄)(y-ȳ))/sum((x-x̄)²)
    and b = ȳ - a x̄. Convert to physical units using the profile context.
    A nonfinite slope yields status "insufficient_data".

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> from pynbodyext.calculate import Fit
    >>> fit = Fit().apply(x(sim)["mass.sum"].profile)
    >>> assert fit.status == "ok" and abs(float(fit.slope) - 2) < 1e-10
    """
    model: str = "linear"

    def __post_init__(self) -> None:
        if self.model != "linear":
            raise ValueError("Supported model: linear. Register another fitter via ProfilePost.")

    def process(self, value: ProfileData) -> FitResult:
        """Fit a line to finite physical coordinates and return the slope, intercept and fit status."""
        if value.y.dtype.kind not in "iuf":
            raise ValueError("Linear fits require real-valued curves")
        mask = np.asarray(value.valid)
        coordinates = tuple(physical_quantity(v, value.context) for v in (value.x, value.y))
        x, y = (np.asarray(v, dtype=float)[mask] for v in coordinates)
        slope, intercept = linear_fit(x, y)
        status = "ok" if np.isfinite(slope) else "insufficient_data"
        ux, uy = (v.units if units.has_unit(v) else units.Unit("1") for v in coordinates)
        return FitResult(status=status, mask=mask, slope=SimArray(slope, uy / ux), intercept=SimArray(intercept, uy))


class PeakBarResult(Measurement):
    """Report the extent of a coherent m=2 interval and properties of its peak ring.

    Attributes
    ----------
    method : str
        ``"peak_ring"`` identifies the annular estimator.
    detected : bool
        Whether the coherent interval passed all requested cuts.
    mask : numpy.ndarray
        Boolean selection of shape (ring,), all false on non-detection.
    strength : float
        Dimensionless m=2 amplitude at the peak.
    length : SimArray
        Outer edge of the last accepted ring in kpc.
    peak_radius : SimArray
        Midpoint of the peak ring in kpc.
    angle : SimArray
        Physical orientation at the peak in radians, modulo pi.
    peak_pattern_speed : SimArray or None
        Peak ring rate in km s^-1 kpc^-1, positive from +x to +y, or
        None if ``pattern_speed`` was false.

    See Also
    --------
    PeakBar : Configure the coherence and strength thresholds.
    pynbodyext.properties.DehnenResult : Windowed particle estimate and errors.

    Notes
    -----
    On non-detection all scalar measurements, including the speed if
    requested, are NaN. A coherent interval can also trace spiral structure.

    Examples
    --------
    With a face-on stellar sample ``sim`` and ``rxy`` plan ``rings``, check
    for detection before using the measured length.

    >>> result = rings(sim).profile.bar()
    >>> length = result.length if result.detected else None
    >>> result.peak_pattern_speed is None
    True
    """

    method: str
    detected: bool
    mask: np.ndarray
    strength: float
    length: SimArray
    peak_radius: SimArray
    angle: SimArray
    peak_pattern_speed: SimArray | None


@dataclass(frozen=True)
class PeakBar(ProfilePost[PeakBarResult], name="bar", requires=("A2", "angle2"), axis="rxy"):
    """Detect a coherent bar around the strongest m=2 ring in a radial profile.

    Apply to a detached ``rxy`` profile containing ``A2`` and ``angle2``
    from a centred, face-on stellar sample, or bind to its profile plan.

    Parameters
    ----------
    min_amplitude : float, default 0.2
        Inclusive lower bound on dimensionless ``A2`` in [0, 1].
    phase_tolerance_deg : float, default 10
        Maximum physical angle difference from the peak in [0, 90] degrees.
    min_bins : int, default 2
        Minimum number of contiguous qualifying rings, at least one.
    pattern_speed : bool, default False
        Also require ``pattern_speed2`` and report its value at the peak.

    Returns
    -------
    PeakBarResult
        ``.apply(profile)`` reports detection, the ring mask, strength,
        outer extent and peak radius (kpc), orientation (rad) and optional
        peak speed (km s^-1 kpc^-1).

    See Also
    --------
    pynbodyext.properties.bar_structure : Apply the criterion to Fourier arrays.
    pynbodyext.properties.DehnenBar : Include radial flux using particles.

    Notes
    -----
    Convert ring edges to kpc with the profile's stored context. The
    ``bar_structure`` calculation compares angles modulo 180 degrees
    on either side of the peak and stops at gaps or failed cuts.
    Too few qualifying rings give ``detected=False`` and NaN measurements.

    Examples
    --------
    Given a face-on stellar sample ``sim`` and ``rxy`` plan ``rings``, select
    columns once and apply the operation without further particle access.

    >>> from pynbodyext.calculate import PeakBar
    >>> profile = rings(sim).profile.select("A2", "angle2")
    >>> result = PeakBar(min_amplitude=0.3).apply(profile)
    >>> result.method
    'peak_ring'
    """

    min_amplitude: float = 0.2
    phase_tolerance_deg: float = 10.0
    min_bins: int = 2
    pattern_speed: bool = False

    def __post_init__(self) -> None:
        _thresholds(self.min_amplitude, self.phase_tolerance_deg, self.min_bins)
        if not isinstance(self.pattern_speed, bool):
            raise ValueError("pattern_speed must be a boolean.")

    @property
    def requires(self) -> tuple[str, ...]:
        """Require A2 and angle2, adding pattern_speed2 only for a peak-ring speed estimate."""
        return self._columns + (("pattern_speed2",) if self.pattern_speed else ())

    def process(self, value: ProfileData) -> PeakBarResult:
        """Detect a coherent m=2 bar and optionally report the pattern speed of its peak ring."""
        data = {
            "modes": (2,),
            "r_min": value.lower.in_units("kpc", **value.context),
            "r_max": value.upper.in_units("kpc", **value.context),
            "amplitude": value.columns["A2"][:, None],
            "angle": value.columns["angle2"][:, None],
        }
        if self.pattern_speed:
            data["pattern_speed"] = value.columns["pattern_speed2"][:, None]
        result = bar_structure(
            data, min_amplitude=self.min_amplitude, phase_tolerance_deg=self.phase_tolerance_deg, min_bins=self.min_bins
        )
        return PeakBarResult(result, method="peak_ring", peak_pattern_speed=result.pop("pattern_speed", None))


class _GridPosts:
    """Discover multi-column operations without running a particle query."""

    def __init__(self, owner: GridProfiles | GridProfilePlan, axis: object) -> None:
        self._owner = owner
        self._axis = axis

    def __dir__(self) -> list[str]:
        return sorted(
            name
            for name, cls in ProfilePost.available().items()
            if issubclass(cls, ProfilePost) and cls._columns and cls.supports_axis(self._axis)
        )

    def __getattr__(self, name: str) -> Any:
        if name not in dir(self):
            raise AttributeError(name)
        cls = ProfilePost.available()[name]

        def call(**settings: Any) -> Any:
            return self._owner.apply(cast("ProfilePost[Any]", cls(**settings)))

        return call


class GridProfiles:
    """Resolve declared fields before applying a joint analysis."""

    def __init__(self, grid: Any) -> None:
        if grid.ndim != 1:
            raise ValueError("Profiles require a 1-D grid")
        self.grid = grid

    @property
    def post(self) -> _GridPosts:
        """Access multi-column profile operations compatible with the measured axis."""
        return _GridPosts(self, self.grid.axes[0].prop)

    def apply(self, op: ProfilePost[T]) -> T:
        """Check the measured axis and apply the operation to its required profile columns."""
        op._check_axis(self.grid.axes[0].prop)
        return op.apply(self.select(*op.requires))

    def select(self, *keys: str | BinQuery[Any]) -> ProfileData:
        """Read the requested grid fields into a detached profile."""
        return AsProfile.select(keys).apply(self.grid)

    def spin_angle(self, reference: ArrayLike = (0.0, 0.0, 1.0)) -> SimArray:
        """Compare saved angular momenta to a reference direction in degrees."""
        return self.post.spin_angle(reference=reference)

    def bar(
        self,
        *,
        min_amplitude: float = 0.2,
        phase_tolerance_deg: float = 10.0,
        min_bins: int = 2,
        pattern_speed: bool = False,
    ) -> PeakBarResult:
        """Measure the coherent m=2 interval on a live or saved annular grid.

        Parameters
        ----------
        min_amplitude : float, default 0.2
            Inclusive lower bound on dimensionless ``A2`` in [0, 1].
        phase_tolerance_deg : float, default 10
            Maximum physical angle difference from the peak in [0, 90] degrees.
        min_bins : int, default 2
            Minimum number of contiguous qualifying rings, at least one.
        pattern_speed : bool, default False
            Read ``pattern_speed2`` and return the peak ring rate.

        Returns
        -------
        PeakBarResult
            Detection flag, mask, length and peak radius (kpc), peak strength,
            angle (rad) and optional ``peak_pattern_speed`` (km s^-1 kpc^-1).

        Raises
        ------
        KeyError
            If a saved grid lacks ``A2``, ``angle2`` or the requested speed.

        See Also
        --------
        PeakBar : Configure the operation for detached profile columns.
        GridProfilePlan.bar : Bind a measurement before evaluating the grid.

        Notes
        -----
        Use a one-dimensional ``rxy`` grid from a centred, face-on disc.
        ``PeakBar`` compares physical angles modulo 180 degrees and stops
        at gaps or failed cuts. Check ``detected`` before interpreting
        the length or rate. Saved grids cannot compute missing columns.

        Examples
        --------
        For a prepared stellar sample ``sim`` and ``rxy`` plan ``rings``,
        measure the rate in the peak ring.

        >>> grid = rings(sim)
        >>> result = grid.profile.bar(pattern_speed=True)
        >>> speed = result.peak_pattern_speed if result.detected else None
        >>> result.method
        'peak_ring'
        """
        return self.apply(PeakBar(min_amplitude, phase_tolerance_deg, min_bins, pattern_speed))


class GridProfilePlan:
    def __init__(self, plan: Any) -> None:
        self.plan = plan

    @property
    def post(self) -> _GridPosts:
        """Discover multi-column profile operations compatible with the planned axis."""
        return _GridPosts(self, self.plan._axes_for_concat()[0].prop)

    def apply(self, op: ProfilePost[T]) -> BoundPost[T]:
        """Check the planned axis and bind the operation to its required profile columns."""
        op._check_axis(self.plan._axes_for_concat()[0].prop)
        return op(self.select(*op.requires))

    def select(self, *keys: str | BinQuery[Any]) -> ProfilePlan:
        """Plan a profile that requests the specified queries from the bin calculator."""
        return cast("ProfilePlan", AsProfile.select(keys)(self.plan._with_queries(keys)))

    def spin_angle(self, reference: ArrayLike = (0.0, 0.0, 1.0)) -> BoundPost[SimArray]:
        """Compare saved angular momenta to a reference direction in degrees."""
        return self.post.spin_angle(reference=reference)

    def bar(
        self,
        *,
        min_amplitude: float = 0.2,
        phase_tolerance_deg: float = 10.0,
        min_bins: int = 2,
        pattern_speed: bool = False,
    ) -> BoundPost[PeakBarResult]:
        """Build a calculator for the coherent m=2 interval on an annular grid.

        Parameters
        ----------
        min_amplitude : float, default 0.2
            Inclusive lower bound on dimensionless ``A2`` in [0, 1].
        phase_tolerance_deg : float, default 10
            Maximum physical angle difference from the peak in [0, 90] degrees.
        min_bins : int, default 2
            Minimum number of contiguous qualifying rings, at least one.
        pattern_speed : bool, default False
            Request ``pattern_speed2`` as well as ``A2`` and ``angle2``.
            This requires stellar velocities in the disc rest frame.

        Returns
        -------
        BoundPost[PeakBarResult]
            A calculator whose ``.run(sim).value`` contains a detection flag,
            mask, length and peak radius (kpc), strength, angle (rad) and
            optional peak rate (km s^-1 kpc^-1).

        See Also
        --------
        GridProfiles.bar : Measure an existing live or saved grid.
        PeakBar : Apply the same thresholds to detached profile columns.

        Notes
        -----
        Use a ``Bin1D("rxy")`` plan on a centred, face-on stellar selection.
        The plan requests the columns before applying ``PeakBar``. Physical
        angles are compared modulo 180 degrees around the peak. Gaps break
        coherence and too few qualifying rings give ``detected=False``.

        Examples
        --------
        Bind a morphology measurement to the ``rxy`` plan ``rings`` and run
        it on a prepared stellar sample ``sim``.

        >>> job = rings.profile.bar(min_bins=2)
        >>> result = job.run(sim).value
        >>> result.peak_pattern_speed is None
        True
        """
        return self.apply(PeakBar(min_amplitude, phase_tolerance_deg, min_bins, pattern_speed))
