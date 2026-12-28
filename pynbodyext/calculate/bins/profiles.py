"""Detached one-dimensional curves and named sets of aligned columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin_angle annotation
from pynbody.array import SimArray  # noqa: TC002 - public annotations

from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.calculate.store.measurements import Measurement

from ._adapters.profiles import _GridPosts, detached_columns, encode_columns, select_columns
from ._adapters.query_metadata import recorded_name

__catalog_system__ = "profile"

if TYPE_CHECKING:
    from .extensions import BinQuery

    _Query = BinQuery[Any]
else:
    from typing import ForwardRef

    from ._adapters.profiles import query_type  # noqa: F401 - resolved by the deferred annotation

    _Query = ForwardRef("query_type()[Any]")


T = TypeVar("T")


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
        """Detach aligned scalar columns, axis geometry and provenance from one 1-D grid.

        Parameters
        ----------
        grid : one-dimensional bin result
            Measured grid with one coordinate axis.
        columns : dict
            One or more output names mapped to scalar fields from this grid.

        Returns
        -------
        ProfileData
            Read-only coordinate and ordinate arrays with conversion context.

        Notes
        -----
        Every field must have the grid's bin shape and belong to this same
        grid object. Each x coordinate is the midpoint of its own interval.
        Separate lower and upper boundaries preserve any gaps.

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> from pynbodyext.calculate.bins.profiles import ProfileData
        >>> grid = bins(sim)
        >>> data = ProfileData.from_columns(grid, {"mass": grid["mass.sum"]})
        >>> assert data.columns["mass"].in_units("Msol").tolist() == [2, 4]
        """
        return cls(**detached_columns(grid, columns))

    def query_name(self, key: str) -> str | None:
        """Read the original query name for a profile column without replaying its recipe.

        Parameters
        ----------
        key : str
            Column name in this profile.

        Returns
        -------
        str or None
            The recorded field name, or None for a column without a versioned query.

        See Also
        --------
        ProfileData.from_columns : Detach fields with their measurement metadata.

        Notes
        -----
        A detached column may carry a display name different from its original query.

        Examples
        --------
        >>> from pynbodyext.calculate import Bin1D, ProfileData
        >>> rings = Bin1D("rxy", edges=[0, 1, 2])
        >>> field = rings(sim)["A2"]
        >>> profile = ProfileData.from_columns(field.bins, {"amplitude": field})
        >>> profile.query_name("amplitude")
        'A2'
        """
        return recorded_name(self.provenance[key])

    @property
    def y(self) -> SimArray:
        """Return the sole ordinate array or reject a profile containing multiple curves.

        Notes
        -----
        Each value retains its measured units and corresponds to the bin at
        the same index in x. No filtering occurs. For multiple curves, read
        columns by name because y would be ambiguous and raises ValueError.

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> curve = bins(sim)["mass.sum"].profile
        >>> assert curve.y.in_units("Msol").tolist() == [2, 4]
        """
        if len(self.columns) != 1:
            raise ValueError("Select one curve for this operation")
        return next(iter(self.columns.values()))

    @property
    def valid(self) -> np.ndarray:
        """Mark samples with finite centre and ordinate values on a single curve.

        Notes
        -----
        For each bin i the mask is true when both x[i] and y[i] are finite. Select a single
        column first. This mask checks the samples independently of gaps between bins.

        Examples
        --------
        Use a single-column ``profile`` with bins [0, 1], [1, 2], [3, 4] kpc and mass = [2,
        NaN, 5] Msol.

        >>> assert profile.valid.tolist() == [True, False, True]
        """
        return np.isfinite(self.x) & np.isfinite(self.y)

    @property
    def gaps(self) -> np.ndarray:
        """Flag adjacent bins whose upper and following lower boundaries differ.

        Notes
        -----
        For N bins the N - 1 flags compare upper[i] and lower[i + 1] by exact inequality. A
        missing ordinate alone does not break geometric continuity.

        Examples
        --------
        Use a single-column ``profile`` with bins [0, 1], [1, 2], [3, 4] kpc and mass = [2,
        NaN, 5] Msol.

        >>> assert profile.gaps.tolist() == [False, True]
        """
        return np.asarray(self.upper[:-1]) != np.asarray(self.lower[1:])

    @property
    def post(self) -> PostNamespace:
        """Access registered profile operations bound to these measured columns."""
        return PostNamespace(ProfilePost.available, self)

    def abundance_gradient(self, fit_range_kpc: tuple[float, float] | None = None) -> AbundanceGradientResult:
        """Fit a logarithmic abundance against physical bin midpoints in kpc.

        Parameters
        ----------
        fit_range_kpc : pair of float, optional
            Increasing nonnegative limits in physical kpc. Include both
            endpoints. By default include the entire radial range.

        Returns
        -------
        AbundanceGradientResult
            Selected bin count and slope in dex per physical kpc.

        Notes
        -----
        Use one r or rxy curve with log_abundance or relative_abundance query
        provenance. A linear number ratio cannot be used directly.
        For finite midpoints r and log abundances y in range the slope is
        sum((r - mean(r)) * (y - mean(y))) / sum((r - mean(r))**2).
        Bins have equal weight. Fewer than two usable bins give NaN.

        Examples
        --------
        Use sim with two stars at projected radii 0.5 and 1.5 kpc, oxygen
        mass fractions 0.01 and 0.1 and hydrogen mass fraction 0.5.

        >>> import numpy as np
        >>> from pynbodyext.calculate import Bin1D
        >>> rings = Bin1D("rxy", edges=[0, 1, 2])
        >>> oxygen = rings.queries.abundance("O", "H")
        >>> curve = rings(sim)[oxygen.log_abundance].profile
        >>> result = curve.abundance_gradient(fit_range_kpc=(0.5, 1.5))
        >>> assert result.fit_count == 2
        >>> np.testing.assert_allclose(result.gradient_dex_per_kpc, 1.0)
        """
        return self.post.abundance_gradient(fit_range_kpc=fit_range_kpc)

    def fit(self, model: str = "linear") -> FitResult:
        """Fit all finite samples with equal weights, retaining their mask.

        Parameters
        ----------
        model : str, default "linear"
            Only the straight-line model is supported.

        Returns
        -------
        FitResult
            Slope, intercept, finite-pair mask and status.

        Notes
        -----
        Use one detached real curve. Convert its centres and values
        to physical units with the saved context. Minimize sum((y - a*x - b)**2)
        over finite pairs, giving each bin equal weight. The slope a has
        units of y per x and the intercept b has units of y. A nonfinite
        slope gives status "insufficient_data".

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> result = bins(sim)["mass.sum"].profile.fit()
        >>> assert result.status == "ok" and result.mask.all()
        >>> assert abs(float(result.slope.in_units("Msol kpc^-1")) - 2) < 1e-10
        """
        return self.post.fit(model=model)


class ProfilePost(Post[ProfileData, T], Generic[T], _host=True):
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
    subclass. Use conditional_requires to map a Boolean setting that defaults
    to False to additional columns needed when it is True. The operation
    receives read-only array views. A single curve supports y and valid.
    Multiple requested columns are available by name.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import ProfilePost, Fit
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
    conditional_requires: ClassVar[Mapping[str, tuple[str, ...]]] = MappingProxyType({})

    def __init_subclass__(
        cls,
        *,
        requires: Sequence[str] | None = None,
        conditional_requires: Mapping[str, Sequence[str]] | None = None,
        axis: str | tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        def columns(names: Sequence[str]) -> tuple[str, ...]:
            if (
                not isinstance(names, Sequence)
                or isinstance(names, str)
                or not all(isinstance(k, str) and k for k in names)
            ):
                raise TypeError("requires must specify a sequence of column names")
            return tuple(names)

        if requires is not None:
            cls._columns = columns(requires)
        if conditional_requires is not None:
            if not isinstance(conditional_requires, Mapping):
                raise TypeError("conditional_requires must map Boolean settings to column names")
            rules = {}
            for flag, names in conditional_requires.items():
                if not isinstance(flag, str) or getattr(cls, flag, None) is not False:
                    raise TypeError(f"conditional_requires needs a Boolean setting defaulting to False, got {flag!r}")
                rules[flag] = columns(names)
            cls.conditional_requires = MappingProxyType(rules)
        if axis is not None:
            cls.axis = axis
        super().__init_subclass__(**kwargs)

    @property
    def requires(self) -> tuple[str, ...]:
        """List the profile columns required for the current operation settings."""
        if not self.conditional_requires:
            return self._columns
        names = list(self._columns)
        for flag, columns in self.conditional_requires.items():
            if getattr(self, flag):
                names.extend(columns)
        return tuple(dict.fromkeys(names))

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
    _config : dict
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

    Notes
    -----
    Coordinates and columns follow the input bin order and preserve their
    units. Select every column needed for subsequent operations before
    detaching the profile. A saved profile cannot recover particle membership.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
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
        """Plan a logarithmic abundance fit against physical bin midpoints in kpc.

        Parameters
        ----------
        fit_range_kpc : pair of float, optional
            Increasing nonnegative limits in physical kpc. Include both
            endpoints. By default include the entire radial range.

        Returns
        -------
        BoundPost[AbundanceGradientResult]
            The plan returns fit_count and gradient_dex_per_kpc when evaluated.

        Notes
        -----
        Select log_abundance or relative_abundance from an r or rxy plan.
        At evaluation use the query provenance to check the logarithmic scale.
        For finite midpoints r and log abundances y in range the slope is
        sum((r - mean(r)) * (y - mean(y))) / sum((r - mean(r))**2).
        Bins have equal weight. Fewer than two usable bins give NaN.

        Examples
        --------
        Use sim with two stars at projected radii 0.5 and 1.5 kpc, oxygen
        mass fractions 0.01 and 0.1 and hydrogen mass fraction 0.5.

        >>> import numpy as np
        >>> from pynbodyext.calculate import Bin1D
        >>> rings = Bin1D("rxy", edges=[0, 1, 2])
        >>> oxygen = rings.queries.abundance("O", "H")
        >>> curve = rings[oxygen.log_abundance].profile
        >>> job = curve.abundance_gradient(fit_range_kpc=(0.5, 1.5))
        >>> result = job(sim)
        >>> assert result.fit_count == 2
        >>> np.testing.assert_allclose(result.gradient_dex_per_kpc, 1.0)
        """
        return self.post.abundance_gradient(fit_range_kpc=fit_range_kpc)

    def fit(self, model: str = "linear") -> BoundPost[FitResult]:
        """Bind a linear fit to this profile plan for later evaluation.

        Parameters
        ----------
        model : str, default "linear"
            Only the straight-line model is supported.

        Returns
        -------
        BoundPost[FitResult]
            On evaluation, return slope, intercept, finite-pair mask and status.

        Notes
        -----
        Select one real curve. Evaluation converts its centres and values
        to physical units with the saved context. Minimize sum((y - a*x - b)**2)
        over finite pairs, giving each bin equal weight. The slope a has
        units of y per x and the intercept b has units of y. A nonfinite
        slope gives status "insufficient_data".

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> job = bins["mass.sum"].profile.fit(model="linear")
        >>> result = job(sim)
        >>> assert result.status == "ok" and result.mask.all()
        >>> assert abs(float(result.slope.in_units("Msol kpc^-1")) - 2) < 1e-10
        """
        return self.post.fit(model=model)


@dataclass(frozen=True)
class AsProfile(Post[Any, ProfileData], name="as_profile"):
    """Extract selected columns from a one-dimensional grid as a detached profile.

    Parameters
    ----------
    keys : tuple, optional
        Encoded column requests. An empty tuple selects the upstream curve.

    Returns
    -------
    ProfileData
        Aligned values, coordinates and interval boundaries in grid order.

    Notes
    -----
    The profile retains measured units and values without live particle
    membership. Include every column needed by subsequent profile operations
    before saving. Bind the selection with a one-dimensional bin plan.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> plan = x.profile.select("count", "mass.sum")
    >>> assert plan.operation == "value.as_profile"
    """

    keys: tuple[Any, ...] = ()

    @classmethod
    def select(cls, keys: tuple[str | _Query, ...]) -> AsProfile:
        """Encode a nonempty selection of named fields or typed queries for profile extraction."""
        return cls(encode_columns(keys))

    def _node_type(self) -> type[ProfilePlan]:
        return ProfilePlan

    def process(self, value: Any) -> ProfileData:
        """Read a single field's profile or assemble the selected grid columns into a profile."""
        if not self.keys:
            return value.profile
        return ProfileData.from_columns(value, select_columns(value, self.keys))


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
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> fit = x["mass.sum"].profile.fit()(sim)
    >>> assert fit.status == "ok" and fit.mask.sum() == 3
    """

    slope: SimArray
    intercept: SimArray
    mask: np.ndarray
    status: str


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


class GridProfiles:
    """Resolve declared fields before applying a joint analysis."""

    def __init__(self, grid: Any) -> None:
        if grid.ndim != 1:
            raise ValueError("Profiles require a 1-D grid")
        self.grid = grid

    @property
    def post(self) -> _GridPosts:
        """Access multi-column profile operations compatible with the measured axis."""
        return _GridPosts(self, self.grid.axes[0].prop, ProfilePost.available)

    def apply(self, op: ProfilePost[T]) -> T:
        """Check the measured axis and apply the operation to its required profile columns."""
        op._check_axis(self.grid.axes[0].prop)
        return op.apply(self.select(*op.requires))

    def select(self, *keys: str | _Query) -> ProfileData:
        """Read the requested grid fields into a detached profile.

        Parameters
        ----------
        *keys : str or BinQuery
            One or more field names or typed queries on the same axis.

        Returns
        -------
        ProfileData
            Detached curves indexed by query name with common bin geometry.

        Notes
        -----
        The fields share interval boundaries and centres. A saved grid must
        already contain every requested column. The selection preserves each
        field's units and provenance without recomputing particle membership.

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> profile = bins(sim).profile.select("mass.sum", "count")
        >>> assert profile.columns["count"].tolist() == [1, 1]
        >>> assert profile.columns["mass.sum"].tolist() == [2, 4]
        """
        return AsProfile.select(keys).apply(self.grid)

    def spin_angle(self, reference: ArrayLike = (0.0, 0.0, 1.0)) -> SimArray:
        """Compare saved angular momenta to a reference direction in degrees.

        Parameters
        ----------
        reference : array-like, default (0, 0, 1)
            Finite nonzero xyz vector in the angular momentum frame.

        Returns
        -------
        SimArray
            One angle from 0 to 180 degrees per radial bin.

        Notes
        -----
        Use r or rxy bins in a common centred position and velocity frame.
        A saved grid needs spin_angular_momentum_x, spin_angular_momentum_y
        and spin_angular_momentum_z. The reference can change offline.
        For total bin angular momentum L = sum(m * (r cross v)) and reference n,
        cos(theta) = (L dot n) / (|L| |n|). Zero angular momentum gives NaN.

        Examples
        --------
        Use sim with two stars on the positive x axis at 0.5 and 1.5 kpc
        moving along +y and -y respectively.

        >>> import numpy as np
        >>> from pynbodyext.calculate import Bin1D
        >>> rings = Bin1D("rxy", edges=[0, 1, 2])
        >>> angles = rings(sim).profile.spin_angle(reference=(0, 0, 1))
        >>> np.testing.assert_allclose(angles.in_units("deg"), [0, 180])
        """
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
        from pynbodyext._assembly import resolve_post

        op = resolve_post("profile.bar")(min_amplitude, phase_tolerance_deg, min_bins, pattern_speed)
        return self.apply(op)


class GridProfilePlan:
    def __init__(self, plan: Any) -> None:
        self.plan = plan

    @property
    def post(self) -> _GridPosts:
        """Discover multi-column profile operations compatible with the planned axis."""
        return _GridPosts(self, self.plan._axes_for_concat()[0].prop, ProfilePost.available)

    def apply(self, op: ProfilePost[T]) -> BoundPost[T]:
        """Check the planned axis and bind the operation to its required profile columns."""
        op._check_axis(self.plan._axes_for_concat()[0].prop)
        return op(self.select(*op.requires))

    def select(self, *keys: str | _Query) -> ProfilePlan:
        """Plan a profile that requests the specified queries from the bin calculator.

        Parameters
        ----------
        *keys : str or BinQuery
            One or more field names or typed queries on the same axis.

        Returns
        -------
        ProfilePlan
            Evaluating the plan returns a detached multi-column ProfileData.

        Notes
        -----
        The plan requests all columns while the measurement frame is active.
        Each bin uses a common particle selection and interval across these
        columns. Read individual curves by name after evaluation.

        Examples
        --------
        Use sim with two stars at x = [0.5, 1.5] kpc and masses [2, 4] Msol.

        >>> from pynbodyext.calculate import Bin1D
        >>> bins = Bin1D("x", edges=[0, 1, 2])
        >>> job = bins.profile.select("mass.sum", "count")
        >>> profile = job(sim)
        >>> assert profile.columns["count"].tolist() == [1, 1]
        >>> assert profile.columns["mass.sum"].tolist() == [2, 4]
        """
        return cast("ProfilePlan", AsProfile.select(keys)(self.plan._with_queries(keys)))

    def spin_angle(self, reference: ArrayLike = (0.0, 0.0, 1.0)) -> BoundPost[SimArray]:
        """Plan the angle of each radial bin's angular momentum to a reference direction.

        Parameters
        ----------
        reference : array-like, default (0, 0, 1)
            Finite nonzero xyz vector in the angular momentum frame.

        Returns
        -------
        BoundPost[SimArray]
            The evaluated plan gives one angle per radial bin in degrees.

        Notes
        -----
        For a centred r or rxy plan, request the three angular momentum
        components using positions and velocities in a common rest frame.
        For total bin angular momentum L = sum(m * (r cross v)) and reference n,
        cos(theta) = (L dot n) / (|L| |n|). Zero angular momentum gives NaN.

        Examples
        --------
        Use sim with two stars on the positive x axis at 0.5 and 1.5 kpc
        moving along +y and -y respectively.

        >>> import numpy as np
        >>> from pynbodyext.calculate import Bin1D
        >>> rings = Bin1D("rxy", edges=[0, 1, 2])
        >>> job = rings.profile.spin_angle(reference=(0, 0, 1))
        >>> angles = job(sim)
        >>> np.testing.assert_allclose(angles.in_units("deg"), [0, 180])
        """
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
        Use a ``Bin1D("rxy", nbins=20)`` plan on a centred, face-on stellar selection.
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
        from pynbodyext._assembly import resolve_post

        op = resolve_post("profile.bar")(min_amplitude, phase_tolerance_deg, min_bins, pattern_speed)
        return self.apply(op)
