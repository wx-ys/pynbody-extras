"""Measure the cosmic web and tidal anisotropy on complete periodic grid products."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation
from pynbodyext.kernels.cosmic_web import _tidal_invariants, _web
from pynbodyext.kernels.values import _array, _reject_masked
from pynbodyext.products._layout import _XYZ, _layout
from pynbodyext.util.arrays import array_unit_context, lengths_in_kpc, scalar_in_units, scaled_values

__all__ = ["TWeb", "TidalAnisotropy", "VWeb", "t_web", "tidal_anisotropy", "v_web"]

_HUBBLE = "km s^-1 Mpc^-1"


def _box(value: Any) -> tuple[float, ...]:
    _reject_masked(value)
    if isinstance(value, str) or units.is_unit(value) or np.ndim(value) == 0:
        lengths = np.full(3, scalar_in_units(value, "kpc", "full_box_size"))
    else:
        lengths = lengths_in_kpc(value)
    if lengths.shape != (3,) or np.any(lengths <= 0):
        raise ValueError("full_box_size must be one positive length or three in xyz order.")
    return tuple(map(float, lengths))


def _radius(value: Any) -> float:
    radius = scalar_in_units(value, "kpc", "smoothing")
    if radius < 0:
        raise ValueError("smoothing must be nonnegative.")
    return radius


def _rate(value: Any) -> float:
    rate = scalar_in_units(value, _HUBBLE, "hubble")
    if rate <= 0:
        raise ValueError("hubble must be positive.")
    return rate


def _settings(plan: Any) -> None:
    """Store canonical physical values, including an immutable copy of the box."""
    plan.full_box_size = _box(plan.full_box_size)
    plan.smoothing = _radius(plan.smoothing)
    plan.threshold = scalar_in_units(plan.threshold, "1", "threshold")
    for key in ("full_box_size", "smoothing", "threshold"):
        record_init_value(plan, key, getattr(plan, key))


def _physical(values: Any, unit: str) -> np.ndarray:
    raw = _array(values)
    context: dict[str, float] = {}
    source = array_unit_context(values, context)
    if units.has_unit(source):
        raw = scaled_values(raw, source.units.ratio(unit, **context))
    data = raw.astype(float, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Supply a finite field in every cell. Coarsen the grid if velocity means are missing.")
    return data


def _measure(
    grid: Mapping[str, Any],
    field: str,
    box: tuple[float, ...],
    smoothing: float,
    threshold: float,
    hubble: float | None,
    return_tensor: bool,
    return_eigenvectors: bool,
) -> dict[str, Any]:
    if not isinstance(return_tensor, bool) or not isinstance(return_eigenvectors, bool):
        raise ValueError("return_tensor and return_eigenvectors must be boolean.")
    if not isinstance(grid, Mapping):
        raise ValueError("Supply a complete periodic grid mapping with physical edges.")
    periodic = grid.get("periodic")
    if not isinstance(periodic, (bool, np.bool_)) or not periodic or "axes" not in grid or "edges" not in grid:
        raise ValueError("Supply the complete periodic parent box with axes, edges and periodic=True.")
    layout = _layout(grid, field)
    if set(layout.axes) != set(_XYZ) or min(layout.shape) < 2:
        raise ValueError("Supply three spatial axes x, y and z with at least two cells each.")
    steps = layout.regular_steps()
    spans = [float(e[-1] - e[0]) for e in layout.edges]
    expected = [box[_XYZ.index(axis)] for axis in layout.axes]
    if not np.allclose(spans, expected, rtol=1e-9, atol=0):
        raise ValueError("Grid extents must match full_box_size. Never use a periodic cutout.")
    if field not in grid:
        raise ValueError(f"Missing grid field {field!r}.")
    if hubble is None:
        # Equal-volume cells have the same density and mass contrast. This
        # allows a velocity deposit's mass denominator to serve both webs.
        matter = grid[field]
        if units.has_unit(matter) and matter.units.is_dimensionless():
            # Scalar product I/O marks bare arrays with an explicit unit of 1.
            data = _physical(matter, "1")
        else:
            try:
                data = _physical(matter, "Msol kpc^-3")
            except units.UnitsException:
                data = _physical(matter, "Msol")
        if data.shape != layout.shape or np.any(data < 0) or not np.any(data > 0):
            raise ValueError("Supply a nonnegative scalar density grid with positive mean and matching shape.")
    else:
        if field == "values" and "cell_measure" in grid and "weight" not in grid:
            raise ValueError("A weighted velocity deposit requires weight_field to produce cell means.")
        if "weight" in grid:
            weight = _array(grid["weight"])
            if weight.shape != layout.shape or not np.isfinite(weight).all() or np.any(weight <= 0):
                raise ValueError("Velocity means require positive finite weight in every cell. Coarsen the grid.")
        data = _physical(grid[field], "km s^-1")
        if data.shape != (*layout.shape, 3):
            raise ValueError("Supply a velocity grid with shape (*grid_shape, 3) in xyz components.")
    result: dict[str, Any] = {
        "axes": layout.axes,
        "edges": layout.edges,
        "periodic": True,
        "full_box_size": SimArray(box, "kpc"),
        "smoothing": SimArray(smoothing, "kpc"),
        "threshold": threshold,
        "method": "t_web" if hubble is None else "v_web",
    }
    if hubble is not None:
        result["hubble"] = SimArray(hubble, _HUBBLE)
    result.update(
        _web(
            data,
            steps,
            layout.axes,
            smoothing,
            threshold,
            hubble_kpc=None if hubble is None else hubble / 1000,
            return_tensor=return_tensor,
            return_eigenvectors=return_eigenvectors,
        )
    )
    return result


def t_web(
    grid: Mapping[str, Any],
    *,
    full_box_size: Any,
    smoothing: Any,
    threshold: float,
    field: str = "density",
    return_tensor: bool = False,
    return_eigenvectors: bool = False,
) -> dict[str, Any]:
    """Classify a complete periodic matter density grid by the gravitational potential Hessian.

    Parameters
    ----------
    grid : mapping
        Uniform 3-D grid with axes, edges, periodic=True and nonnegative matter density
        or cell mass with positive mean. Bare units are physical kpc, Msol/kpc³ and Msol.
    full_box_size : length or triple
        Independently known parent side or xyz lengths in physical kpc. Supplying
        these asserts complete coverage, including any coarse exterior.
    smoothing : length
        Gaussian standard deviation in physical kpc. Zero disables smoothing.
    threshold : float
        Dimensionless threshold for counting compressive axes.
    field : str, default "density"
        Density, mass or a nonnegative dimensionless density ratio. Use
        "weight" for a mass-weighted velocity deposit.
    return_tensor : bool, default False
        Include the symmetric xyz matrix at each cell.
    return_eigenvectors : bool, default False
        Include unit eigenvectors as columns in xyz coordinates.

    Returns
    -------
    dict
        Grid geometry, method, full_box_size, smoothing, threshold, descending dimensionless
        eigenvalues (..., 3) and uint8 web_type on the original grid. Codes 0, 1, 2 and 3
        mean void, sheet, filament and knot. Optional tensor and eigenvectors end in (3, 3).

    See Also
    --------
    TWeb : Bind the measurement to a calculator.
    tidal_anisotropy : Reuse the tidal eigenvalues for continuous environments.

    Notes
    -----
    Solve the normalized Poisson equation with zero DC mode. The Fourier
    multiplier is k_i k_j / k² times exp(-k² smoothing²/2) on the density
    contrast. The trace recovers the smoothed contrast. Count eigenvalues
    strictly above threshold. Magnitudes up to 16 float64 epsilons times the
    largest absolute eigenvalue on the grid are resolved as zero. Repeated
    eigenvalues leave directions ambiguous.
    Periodic wrapping alone cannot establish that a particle selection is complete.
    A galaxy cutout is invalid even when its edges can be wrapped.

    References
    ----------
    Forero-Romero et al. (2009), Appendix A, doi:10.1111/j.1365-2966.2009.14885.x.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import t_web
    >>> grid = dict(axes=tuple("xyz"), edges=(np.arange(5),) * 3, periodic=True, density=np.ones((4,) * 3))
    >>> t = t_web(grid, full_box_size=4, smoothing=1, threshold=0.2)
    >>> assert not t["web_type"].any()
    """
    return _measure(
        grid,
        field,
        _box(full_box_size),
        _radius(smoothing),
        scalar_in_units(threshold, "1", "threshold"),
        None,
        return_tensor,
        return_eigenvectors,
    )


def v_web(
    grid: Mapping[str, Any],
    *,
    full_box_size: Any,
    smoothing: Any,
    threshold: float,
    hubble: Any,
    field: str = "values",
    return_tensor: bool = False,
    return_eigenvectors: bool = False,
) -> dict[str, Any]:
    """Classify a complete periodic peculiar velocity grid by its symmetric shear.

    Parameters
    ----------
    grid : mapping
        Regular spatial axes, physical edges in kpc, periodic=True and finite
        cell velocities in km/s with xyz components last. Exclude Hubble flow.
    full_box_size : length or triple
        Parent box side or xyz lengths in physical kpc. Supply only for a full volume.
    smoothing : length
        Gaussian standard deviation in physical kpc, zero for no smoothing.
    threshold : float
        Dimensionless strict lower bound for a compressive eigenvalue.
    hubble : rate
        Positive Hubble normalization H0, bare in km/s/Mpc.
    field : str, default "values"
        Vector field of cell means with shape (*grid_shape, 3).
    return_tensor : bool, default False
        Include the symmetric xyz shear at each cell.
    return_eigenvectors : bool, default False
        Include unit eigenvectors as columns in xyz coordinates.

    Returns
    -------
    dict
        Original grid order, method, box size, smoothing, threshold, hubble, descending
        dimensionless eigenvalues (..., 3) and uint8 web_type from 0 (void) through 1
        (sheet) and 2 (filament) to 3 (knot). Optional tensor and eigenvectors end in (3, 3).

    See Also
    --------
    VWeb : Classify an upstream velocity deposit.
    t_web : Measure the gravitational environment.

    Notes
    -----
    Differentiate the Gaussian-smoothed peculiar velocity in physical coordinates
    using Fourier modes. The shear is -(dv_i/dr_j + dv_j/dr_i)/(2 H0). Positive
    eigenvalues indicate compression. Count values strictly above threshold.
    The near-zero resolution is the same as for t_web. Empty velocity cells
    are undefined. Coarsen the mesh before measuring.

    References
    ----------
    Hoffman et al. (2012), equation 4, doi:10.1111/j.1365-2966.2012.21553.x.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import v_web
    >>> grid = dict(axes=tuple("xyz"), edges=(np.arange(5),) * 3, periodic=True, values=np.ones((4, 4, 4, 3)))
    >>> v = v_web(grid, full_box_size=4, smoothing=1, threshold=0.4, hubble=70)
    >>> assert not v["eigenvalues"].any()
    """
    return _measure(
        grid,
        field,
        _box(full_box_size),
        _radius(smoothing),
        scalar_in_units(threshold, "1", "threshold"),
        _rate(hubble),
        return_tensor,
        return_eigenvectors,
    )


def tidal_anisotropy(web: Any) -> dict[str, Any]:
    """Measure dimensionless tidal anisotropy from potential Hessian eigenvalues.

    Parameters
    ----------
    web : mapping or array-like
        A t_web result or dimensionless tidal eigenvalues of shape (..., 3) in
        any order. Supply gravitational eigenvalues only.

    Returns
    -------
    dict
        Dimensionless delta, q2 and alpha for each input triple. A T-web input
        also retains the grid geometry, smoothing scale and classification threshold.
        Alpha is NaN where the normalized density is nonpositive or unresolved.

    See Also
    --------
    t_web : Construct tidal eigenvalues on a periodic grid.
    TidalAnisotropy : Reuse a TWeb dependency in a calculator graph.

    Notes
    -----
    Delta is the trace, q2 is half the sum of squared pairwise differences
    and alpha is sqrt(q2)/(1 + delta). The threshold has no role in the ratio.
    This reduction performs no additional smoothing or Fourier transforms.

    References
    ----------
    Paranjape, Hahn & Sheth (2018), equations 9 and 10, arXiv:1706.09906.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import tidal_anisotropy
    >>> a = tidal_anisotropy([[1, 0, 0], [1, 1, 1]])
    >>> np.testing.assert_allclose(a["alpha"], [0.5, 0])
    """
    result: dict[str, Any] = {}
    if isinstance(web, Mapping):
        metadata = ("axes", "edges", "periodic", "full_box_size", "smoothing", "threshold")
        if web.get("method") != "t_web" or not all(key in web for key in (*metadata, "eigenvalues")):
            raise ValueError("Supply a T-web result with geometry and eigenvalues, or raw tidal eigenvalue triples.")
        result = {key: web[key] for key in metadata}
        result["method"] = "tidal_anisotropy"
        eigenvalues = _physical(web["eigenvalues"], "1")
        if eigenvalues.shape[:-1] != tuple(len(e) - 1 for e in web["edges"]):
            raise ValueError("Tidal eigenvalues must match the grid shape.")
    else:
        eigenvalues = _physical(web, "1")
    if eigenvalues.shape[-1:] != (3,):
        raise ValueError("Tidal eigenvalues must have shape (..., 3).")
    result.update(_tidal_invariants(eigenvalues))
    return result


@PostprocessorBase.dataclass
class TWeb(PostprocessorBase[dict[str, Any]]):
    """Classify a periodic density deposit by the Hessian of its normalized gravitational potential.

    Parameters
    ----------
    full_box_size : length or triple
        Known parent side or xyz lengths in physical kpc. Supply only for a complete box.
    smoothing : length
        Physical Gaussian standard deviation in kpc, zero for no smoothing.
    threshold : float
        Dimensionless strict threshold for compressive eigenvalues.
    field : str, default "density"
        Nonnegative mass density in Msol/kpc³, cell mass in Msol or density ratio. Use
        "weight" for the denominator of a mass-weighted velocity deposit.
    return_tensor : bool, default False
        Include the full symmetric xyz matrix per cell.
    return_eigenvectors : bool, default False
        Include unit eigenvectors as xyz columns, in descending eigenvalue order.
    source : calculator
        Complete periodic uniform 3-D density grid in any spatial axis order.

    Returns
    -------
    dict
        Grid metadata, dimensionless eigenvalues (..., 3) and web_type (0 void,
        1 sheet, 2 filament, 3 knot), optionally tensor and eigenvectors (..., 3, 3).

    See Also
    --------
    t_web : Analyze a detached density grid.
    TidalAnisotropy : Reuse the measured tidal field.

    Notes
    -----
    The trace equals the Gaussian-smoothed density contrast. The number of
    eigenvalues above threshold sets the class. Include the entire parent
    volume and all material mass. A wrapped zoom region is insufficient.

    Examples
    --------
    Use a full 6 kpc periodic box with one equal-mass particle per cell centre
    and a uniform three-dimensional bin plan named bins.

    >>> from pynbodyext.properties import ParticleDeposit, TWeb
    >>> mass = ParticleDeposit(bins, periodic=True)
    >>> tide = TWeb(full_box_size=6, smoothing=1, threshold=0.2, source=mass)
    >>> assert not tide(sim)["web_type"].any()
    """

    signature_name = "pynbodyext.properties.TWeb"
    full_box_size: Any
    smoothing: Any
    threshold: float
    field: str = "density"
    return_tensor: bool = False
    return_eigenvectors: bool = False

    def __post_init__(self) -> None:
        _settings(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Analyze the complete parent density grid in its original bin order."""
        return t_web(
            value,
            full_box_size=self.full_box_size,
            smoothing=self.smoothing,
            threshold=self.threshold,
            field=self.field,
            return_tensor=self.return_tensor,
            return_eigenvectors=self.return_eigenvectors,
        )


@PostprocessorBase.dataclass
class VWeb(PostprocessorBase[dict[str, Any]]):
    """Classify a periodic grid of peculiar velocity means by its normalized shear.

    Parameters
    ----------
    full_box_size : length or triple
        Known parent side or xyz lengths in physical kpc. Supply only for a complete box.
    smoothing : length
        Physical Gaussian standard deviation in kpc, zero for no smoothing.
    threshold : float
        Dimensionless strict threshold for compressive eigenvalues.
    hubble : rate
        Positive H0 in km/s/Mpc for physical gradients.
    field : str, default "values"
        Velocity means in km/s with xyz components last.
    return_tensor : bool, default False
        Include the symmetric xyz shear per cell.
    return_eigenvectors : bool, default False
        Include unit eigenvectors as xyz columns, in descending eigenvalue order.
    source : calculator
        Complete periodic uniform 3-D velocity grid with a finite mean at every cell.

    Returns
    -------
    dict
        Grid metadata, dimensionless eigenvalues (..., 3) and web_type (0 void,
        1 sheet, 2 filament, 3 knot), optionally tensor and eigenvectors (..., 3, 3).

    See Also
    --------
    v_web : Analyze a detached velocity field.
    TWeb : Measure the gravitational environment.

    Notes
    -----
    The negative symmetric gradient divided by H0 makes compression positive.
    Smooth the cell means after deposition. Exclude the Hubble flow and choose
    the particle weighting explicitly. A constant velocity has zero shear.

    Examples
    --------
    Use a complete 6 kpc periodic box with a uniform velocity and one particle
    at every cell centre of the three-dimensional plan bins.

    >>> from pynbodyext.properties import ParticleDeposit, VWeb
    >>> velocity = ParticleDeposit(bins, "vel", weight_field="mass", periodic=True)
    >>> shear = VWeb(full_box_size=6, smoothing=1, threshold=0.4, hubble=70, source=velocity)
    >>> assert not shear(sim)["web_type"].any()
    """

    signature_name = "pynbodyext.properties.VWeb"
    full_box_size: Any
    smoothing: Any
    threshold: float
    hubble: Any
    field: str = "values"
    return_tensor: bool = False
    return_eigenvectors: bool = False

    def __post_init__(self) -> None:
        _settings(self)
        self.hubble = _rate(self.hubble)
        record_init_value(self, "hubble", self.hubble)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Analyze a full grid of peculiar velocity means in its original bin order."""
        return v_web(
            value,
            full_box_size=self.full_box_size,
            smoothing=self.smoothing,
            threshold=self.threshold,
            hubble=self.hubble,
            field=self.field,
            return_tensor=self.return_tensor,
            return_eigenvectors=self.return_eigenvectors,
        )


@PostprocessorBase.dataclass
class TidalAnisotropy(PostprocessorBase[dict[str, Any]]):
    """Reuse a T-web grid to measure the continuous tidal anisotropy in every cell.

    Parameters
    ----------
    source : calculator
        A TWeb plan providing the potential Hessian eigenvalues and geometry.

    Returns
    -------
    dict
        Grid metadata and dimensionless delta, q2 and alpha on the original grid.
        Undefined alpha values are NaN.

    See Also
    --------
    tidal_anisotropy : Evaluate a measured grid or individual eigenvalue triples.

    Notes
    -----
    Divide the square root of half the sum of squared eigenvalue differences
    by one plus their sum. The upstream smoothing scale sets the environment.
    No further transforms or thresholding are required.

    Examples
    --------
    Use a full 6 kpc periodic box with one equal mass at each cell centre of bins.

    >>> import numpy as np
    >>> from pynbodyext.properties import ParticleDeposit, TWeb, TidalAnisotropy
    >>> tide = TWeb(full_box_size=6, smoothing=1, threshold=0.2, source=ParticleDeposit(bins, periodic=True))
    >>> alpha = TidalAnisotropy(source=tide)
    >>> np.testing.assert_allclose(alpha(sim)["alpha"], 0, atol=1e-14)
    """

    signature_name = "pynbodyext.properties.TidalAnisotropy"

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Reduce the measured tidal eigenvalues without re-evaluating the field."""
        return tidal_anisotropy(value)
