"""Detached elliptical isophotes, numerical profiles and detector coordinates."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import scalar_in_units

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D


_Float = TypeVar("_Float")
_Count = TypeVar("_Count")
_Flag = TypeVar("_Flag")


@dataclass(frozen=True, eq=False, repr=False)
class _Measurements(Generic[_Float, _Count, _Flag]):
    """Use the same named quantities on one ring and on an entire profile."""

    sma: _Float
    intens: _Float
    int_err: _Float
    int_err_fit: _Float
    eps: _Float
    ellip_err: _Float
    pa: _Float
    pa_err: _Float
    x0: _Float
    x0_err: _Float
    y0: _Float
    y0_err: _Float
    rms: _Float
    pix_stddev: _Float
    grad: _Float
    grad_error: _Float
    grad_r_error: _Float
    sarea: _Float
    ndata: _Count
    nflag: _Count
    niter: _Count
    valid: _Flag
    stop_code: _Count
    tflux_e: _Float
    tflux_c: _Float
    npix_e: _Count
    npix_c: _Count
    a3: _Float
    b3: _Float
    a4: _Float
    b4: _Float
    a3_err: _Float
    b3_err: _Float
    a4_err: _Float
    b4_err: _Float

    @property
    def intensity(self) -> _Float:
        """Mean intensity of retained samples."""
        return self.intens

    @property
    def intensity_err(self) -> _Float:
        """Standard error of the mean intensity accounting for shared bilinear pixels."""
        return self.int_err

    @property
    def intensity_err_fit(self) -> _Float:
        """Mean intensity uncertainty including the free geometry at fixed radius."""
        return self.int_err_fit

    @property
    def ellipticity(self) -> _Float:
        """One minus the ratio of minor and major axes."""
        return self.eps

    @property
    def gradient_err(self) -> _Float:
        """Standard error of the radial gradient."""
        return self.grad_error

    @property
    def gradient_rel_err(self) -> _Float:
        """Gradient error divided by the absolute slope."""
        return self.grad_r_error

    @property
    def n_iter(self) -> _Count:
        """Number of geometry iterations."""
        return self.niter

    @property
    def n_data(self) -> _Count:
        """Number of retained samples."""
        return self.ndata

    @property
    def n_flag(self) -> _Count:
        """Number of rejected samples."""
        return self.nflag

    @property
    def a_3(self) -> _Float:
        """Normalized third-order sine coefficient."""
        return self.a3

    @property
    def b_3(self) -> _Float:
        """Normalized third-order cosine coefficient."""
        return self.b3

    @property
    def a_4(self) -> _Float:
        """Normalized fourth-order sine coefficient."""
        return self.a4

    @property
    def b_4(self) -> _Float:
        """Normalized fourth-order cosine coefficient."""
        return self.b4

    @property
    def a_3_err(self) -> _Float:
        """Formal uncertainty of a3."""
        return self.a3_err

    @property
    def b_3_err(self) -> _Float:
        """Formal uncertainty of b3."""
        return self.b3_err

    @property
    def a_4_err(self) -> _Float:
        """Formal uncertainty of a4."""
        return self.a4_err

    @property
    def b_4_err(self) -> _Float:
        """Formal uncertainty of b4."""
        return self.b4_err

    def keys(self) -> tuple[str, ...]:
        """Return the numerical field names, retaining the original column spelling."""
        return _NAMES

    def to_dict(self) -> dict[str, Any]:
        """Return the numerical fields without copying arrays or including sample positions."""
        return {name: getattr(self, name) for name in _NAMES}

    def _field(self, name: str) -> Any:
        if name not in _NAMES and not isinstance(getattr(_Measurements, name, None), property):
            raise KeyError(name)
        return getattr(self, name)


_NAMES = tuple(field.name for field in fields(_Measurements))


def _check_samples(xy: np.ndarray, count: int) -> None:
    if not isinstance(xy, np.ndarray) or xy.shape != (count, 2) or xy.dtype.kind != "f":
        raise ValueError("Each isophote requires one coordinate pair per retained sample.")


@dataclass(frozen=True, eq=False, repr=False)
class Isophote(_Measurements[float, int, bool]):
    """Measure one fitted ellipse, its photometry and its formal errors.

    Select a ring with profile[index] or profile.get_closest(sma).

    Attributes
    ----------
    sma, x0, y0 : scalar
        Semimajor axis and centre in common x-axis units.
    eps, pa : float
        Ellipticity and position angle in radians from +x towards +y.
    intensity, int_err, int_err_fit : scalar
        Mean brightness, error conditional on the ellipse, and linearized
        error including the response of fitted geometry to pixel noise.
    x0_err, y0_err, ellip_err, pa_err : scalar
        Formal geometry errors, NaN for fixed or unmeasured parameters.
    a3, b3, a4, b4 : float
        Normalized sine and cosine terms. Append _err for formal errors.
    valid, stop_code, n_iter : scalar
        Usable measurement, reason for stopping and number of iterations.

    Notes
    -----
    The measured sample locations exclude masks and clipped points.
    The analytic ellipse describes the whole fitted path. No pixels from
    the source image are needed to draw either set of coordinates.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((81, 81)) - 40
    >>> ring = ImageData(np.exp(-(x * x + 2 * y * y) / 500)).fit_isophotes(15)[0]
    >>> assert ring.valid and len(ring.sampled_coordinates()[0]) == ring.n_data
    """

    _samples: np.ndarray
    _y_scale: float
    method: str = "classic"
    sampling: str = "polar"

    def __post_init__(self) -> None:
        _check_samples(self._samples, self.ndata)
        self._samples.flags.writeable = False
        if not np.isfinite(self._y_scale) or self._y_scale <= 0:
            raise ValueError("The detector y scale must be finite and positive.")

    def __repr__(self) -> str:
        return f"Isophote(sma={self.sma}, eps={self.eps:.5g}, pa={self.pa:.5g}, stop_code={self.stop_code})"

    def __getitem__(self, name: str) -> Any:
        """Read a scalar measurement by its column name or alias."""
        return self._field(name)

    def _isophote_payload(self) -> dict[str, Any]:
        return _payload(self, single=True)

    def sampled_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the retained x and y sample locations in common x-axis units."""
        return self._samples[:, 0], self._samples[:, 1]

    def coordinates(self, n: int = 361) -> tuple[np.ndarray, np.ndarray]:
        """Return n points on the ideal ellipse in common x-axis units, including the closing point."""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 4:
            raise ValueError("n must be an integer of at least four, including the closing point.")
        t = np.linspace(0.0, 2 * np.pi, n)
        u, v = np.cos(t), (1 - self.eps) * np.sin(t)
        v[-1] = 0
        c, s = np.cos(self.pa), np.sin(self.pa)
        return self.x0 + self.sma * (c * u - s * v), self.y0 + self.sma * (s * u + c * v)

    def plot(self, ax: Axes, *, n: int = 361, **kwargs: Any) -> Line2D:
        """Draw the closed ellipse on supplied image axes and return the line artist.

        The y axis is converted back to the original detector units. Pass
        line options such as color and linewidth through to ax.plot.
        """
        x, y = self.coordinates(n)
        return ax.plot(np.asarray(x), np.asarray(y) / self._y_scale, **kwargs)[0]


def _scalar(values: np.ndarray, index: int) -> Any:
    # Integer indexing strips SimArray units. A zero-dimensional view keeps them.
    if units.has_unit(values):
        return values[index : index + 1].reshape(())
    return values[index].item()


@dataclass(frozen=True, eq=False, repr=False)
class IsophoteList(_Measurements[np.ndarray, np.ndarray, np.ndarray]):
    """Collect fitted elliptical isophotes as a radial sequence with named array columns.

    ImageData.fit_isophotes returns this type for both one and many radii.
    Iteration and integer indexing yield Isophote objects. Slices, integer
    arrays and boolean masks yield another IsophoteList.

    Attributes
    ----------
    sma, x0, y0, x0_err, y0_err : ndarray
        Radius, centre and centre errors in common x-axis units.
    eps, ellip_err, pa, pa_err : ndarray
        Ellipticity, position angle in radians and their respective errors.
    intens, int_err, int_err_fit, rms, pix_stddev : ndarray
        Mean intensity, its conditional error and its error with fitted
        geometry, scatter and estimated pixel scatter.
    grad, gradient_err, gradient_rel_err : ndarray
        Slope per x-axis unit, its absolute error and fractional error.
    n_data, n_flag, n_iter, stop_code, valid : ndarray
        Sampling counts, iterations, stopping reason and usability mask.
    tflux_e, tflux_c, npix_e, npix_c : ndarray
        Pixel sums and counts within the ellipse and corresponding circle.
    a3, b3, a4, b4, a3_err, b3_err, a4_err, b4_err : ndarray
        Dimensionless higher harmonics and their propagated errors.

    Notes
    -----
    Select valid rows before interpreting a profile. Fixed geometry counts
    as valid and has no fitted geometry errors. Formal uncertainties account
    for shared bilinear pixels and assume independent, equal-variance
    input pixels. Correlations from earlier smoothing are not included.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((81, 81)) - 40
    >>> fit = ImageData(np.exp(-(x * x + 2 * y * y) / 500)).fit_isophotes([8, 12, 20])
    >>> assert fit[fit.valid].get_closest(13).sma == 12
    """

    _samples: tuple[np.ndarray, ...]
    _y_scale: float
    method: str = "classic"
    sampling: str = "polar"

    def __post_init__(self) -> None:
        size = len(self._samples)
        for name in _NAMES:
            column = getattr(self, name)
            if not isinstance(column, np.ndarray) or column.shape != (size,) or column.dtype.kind not in "fiub":
                raise ValueError(f"Expected a numerical {name} column with {size} entries.")
            column.flags.writeable = False
        if not np.isfinite(self._y_scale) or self._y_scale <= 0:
            raise ValueError("The detector y scale must be finite and positive.")
        for xy, count in zip(self._samples, self.ndata, strict=True):
            _check_samples(xy, count)
            xy.flags.writeable = False

    def __repr__(self) -> str:
        return f"IsophoteList(rings={len(self)}, valid={np.count_nonzero(self.valid)})"

    def __len__(self) -> int:
        return len(self.sma)

    def __iter__(self) -> Iterator[Isophote]:
        """Yield the ellipses in profile order, including unsuccessful fits."""
        for index in range(len(self)):
            yield self[index]

    @overload
    def __getitem__(self, index: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, index: int | np.integer) -> Isophote: ...

    @overload
    def __getitem__(self, index: slice | np.ndarray | list[int] | list[bool]) -> IsophoteList: ...

    def __getitem__(self, index: Any) -> Any:
        """Read a column by name, a single ring by index or a profile by selection."""
        if isinstance(index, str):
            return self._field(index)
        if isinstance(index, (int, np.integer)) and not isinstance(index, bool):
            i = int(index)
            if i < 0:
                i += len(self)
            if not 0 <= i < len(self):
                raise IndexError("Isophote index out of range.")
            row = {name: _scalar(getattr(self, name), i) for name in _NAMES}
            return Isophote(
                **row, _samples=self._samples[i], _y_scale=self._y_scale, method=self.method, sampling=self.sampling
            )
        indices = np.arange(len(self))[index]
        if indices.ndim != 1:
            raise IndexError("Choose an integer, slice or one-dimensional isophote selection.")
        columns = {name: getattr(self, name)[index] for name in _NAMES}
        return IsophoteList(
            **columns,
            _samples=tuple(self._samples[i] for i in indices),
            _y_scale=self._y_scale,
            method=self.method,
            sampling=self.sampling,
        )

    def get_closest(self, sma: Any, *, valid_only: bool = False) -> Isophote:
        """Select the nearest radius, optionally restricting the search to usable rings."""
        if not len(self):
            raise ValueError("Cannot select a ring from an empty profile.")
        radius = scalar_in_units(sma, getattr(self.sma, "units", None), "sma")
        distance = np.abs(np.asarray(self.sma) - radius)
        if valid_only:
            if not self.valid.any():
                raise ValueError("No valid isophotes in this profile.")
            distance[~self.valid] = np.inf
        return self[int(np.argmin(distance))]

    def plot(self, ax: Axes, *, n: int = 361, **kwargs: Any) -> list[Line2D]:
        """Plot valid rings on supplied image axes and return their line artists in profile order."""
        return [ring.plot(ax, n=n, **kwargs) for ring in self if ring.valid]

    def _isophote_payload(self) -> dict[str, Any]:
        return _payload(self, single=False)


def _payload(value: Isophote | IsophoteList, *, single: bool) -> dict[str, Any]:
    return {
        "columns": value.to_dict(),
        "samples": value._samples,
        "scale": value._y_scale,
        "method": value.method,
        "sampling": value.sampling,
        "single": single,
    }
