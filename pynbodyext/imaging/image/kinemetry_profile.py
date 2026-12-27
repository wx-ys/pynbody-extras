"""Typed, portable velocity profiles and their individual kinematic ellipses."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

import numpy as np

from pynbodyext.util.arrays import scalar_in_units

from ._rings import closest_index, coordinates, scalar

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

_Value = TypeVar("_Value")
_Count = TypeVar("_Count")
_Flag = TypeVar("_Flag")


@dataclass(frozen=True, eq=False, repr=False)
class _Columns(Generic[_Value, _Count, _Flag]):
    sma: _Value
    x0: _Value
    y0: _Value
    pa_deg: _Value
    axis_pa_deg: _Value
    q: _Value
    q_at_bound: _Flag
    a0: _Value
    a1: _Value
    b1: _Value
    a3: _Value
    b3: _Value
    a5: _Value
    b5: _Value
    k1: _Value
    k3: _Value
    k5: _Value
    k5_over_k1: _Value
    k1_err: _Value
    k5_err: _Value
    k5_over_k1_err: _Value
    rms: _Value
    ndata: _Count
    nflag: _Count
    coverage: _Value
    niter: _Count
    stop_code: _Count
    valid: _Flag
    _y_scale: float

    def keys(self) -> tuple[str, ...]:
        """Return the physical column names and quality flags in profile order."""
        return _NAMES

    def to_dict(self) -> dict[str, Any]:
        """Return a shallow mapping of the measurements."""
        return {key: getattr(self, key) for key in _NAMES}

    def _field(self, name: str) -> Any:
        if name not in _NAMES:
            raise KeyError(name)
        return getattr(self, name)

    def _kinemetry_payload(self) -> dict[str, Any]:
        return {"columns": self.to_dict(), "scale": self._y_scale, "single": isinstance(self, KinemetryRing)}


_NAMES = tuple(field.name for field in fields(_Columns) if not field.name.startswith("_"))


@dataclass(frozen=True, eq=False, repr=False)
class KinemetryRing(_Columns[float, int, bool]):
    """Inspect one fitted velocity ellipse and evaluate its harmonic model.

    Attributes
    ----------
    sma, x0, y0 : scalar
        Semimajor axis and centre in the input x-axis unit.
    pa_deg, axis_pa_deg, q : float
        Receding PA, harmonic reference angle and axis ratio.
    a0, a1, b1, a3, b3, a5, b5 : scalar
        Intercept and signed sine and cosine coefficients in velocity units.
    k1, k3, k5, k5_over_k1 : scalar
        Harmonic amplitudes and dimensionless fifth-to-first ratio.
    valid, stop_code, coverage : scalar
        Usability, reason for stopping and retained sample fraction.

    Notes
    -----
    Evaluate the model in the frame of axis_pa_deg, which can point to
    the approaching side. The receding side is 180 degrees away if b1 < 0.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((61, 61)) - 30
    >>> ring = ImageData(5 + 2 * x).kinemetry(12, pa_deg=0, q=1)[0]
    >>> np.testing.assert_allclose(ring.model([0, np.pi]), [29, -19])
    """

    def __post_init__(self) -> None:
        if not np.isfinite(self._y_scale) or self._y_scale <= 0:
            raise ValueError("The detector y scale must be finite and positive.")
        for key in _NAMES:
            value = np.asarray(getattr(self, key))
            if value.ndim or value.dtype.kind not in "fiub":
                raise ValueError(f"Expected a scalar {key} measurement.")

    def __repr__(self) -> str:
        return f"KinemetryRing(sma={self.sma}, pa_deg={self.pa_deg:.5g}, q={self.q:.5g}, stop_code={self.stop_code})"

    def __getitem__(self, name: str) -> Any:
        """Read a scalar by its column name."""
        return self._field(name)

    def coordinates(self, n: int = 361) -> tuple[np.ndarray, np.ndarray]:
        """Return a closed ellipse starting at the harmonic reference axis in common x-axis units."""
        return coordinates(self.x0, self.y0, self.sma, self.q, np.deg2rad(self.axis_pa_deg), n)

    def model(self, psi: np.typing.ArrayLike, *, circular: bool = False) -> np.ndarray:
        """Evaluate V(ψ) at eccentric anomalies in radians, starting at axis_pa_deg.

        With circular=True keep only the fitted intercept and B1 cos(ψ).
        The full model adds A1 sin(ψ) and the order-three and order-five terms.
        """
        angle = np.asarray(psi, dtype=float)
        result = self.a0 + self.b1 * np.cos(angle)
        if circular:
            return result
        return (
            result
            + self.a1 * np.sin(angle)
            + self.a3 * np.sin(3 * angle)
            + self.b3 * np.cos(3 * angle)
            + self.a5 * np.sin(5 * angle)
            + self.b5 * np.cos(5 * angle)
        )

    def plot(self, ax: Axes, *, n: int = 361, **kwargs: Any) -> Line2D:
        """Draw the fitted ellipse on supplied axes in the original detector units."""
        x, y = self.coordinates(n)
        return ax.plot(np.asarray(x), np.asarray(y) / self._y_scale, **kwargs)[0]


@dataclass(frozen=True, eq=False, repr=False)
class KinemetryProfile(_Columns[np.ndarray, np.ndarray, np.ndarray]):
    """Read per-radius kinematic ellipses, velocity harmonics and fit diagnostics.

    Attributes
    ----------
    sma, x0, y0 : ndarray
        Semimajor axis and centre in common x-axis units.
    pa_deg, axis_pa_deg : ndarray
        Receding direction in [0, 360) and harmonic reference angle in degrees,
        both measured from +x towards +y. A free reference is in [0, 180).
    q, q_at_bound : ndarray
        Minor-to-major ratio and whether a free ratio reached a search limit.
    a0, a1, b1, a3, b3, a5, b5 : ndarray
        Intercept, signed sine and cosine coefficients in velocity units.
    k1, k3, k5, k5_over_k1 : ndarray
        Amplitudes in velocity units and dimensionless relative departure from rotation.
    k1_err, k5_err, k5_over_k1_err : ndarray
        Conditional errors from independent pixels or bins, NaN when unavailable.
    rms : ndarray
        Unweighted RMS of the full model residual in velocity units.
    ndata, nflag, coverage, niter : ndarray
        Retained and rejected samples, retained fraction and refinement iterations.
    valid, stop_code : ndarray
        Usable rows and stopping codes. Codes 0 and 4 are fitted and fixed,
        1 insufficient coverage, 2 iteration limit, 3 singular sampling,
        5 unconstrained flattening and 6 insufficient rotation.

    Notes
    -----
    Read columns by name or attribute. Index with an integer for a KinemetryRing,
    a slice or a Boolean selection for another profile. Inspect k1 and coverage
    before interpreting jumps in PA or k5_over_k1. Formal errors condition on
    the geometry and assume independent pixels or independent labelled
    bins. Additional correlations introduced by the PSF are excluded.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((61, 61)) - 30
    >>> v = 100 * x / np.sqrt(4 + x * x + 2 * y * y)
    >>> profile = ImageData(v).kinemetry([8, 12, 20])
    >>> assert profile[profile.valid].get_closest(13).sma == 12
    """

    def __post_init__(self) -> None:
        if not np.isfinite(self._y_scale) or self._y_scale <= 0:
            raise ValueError("The detector y scale must be finite and positive.")
        for name in _NAMES:
            column = getattr(self, name)
            if not isinstance(column, np.ndarray) or column.ndim != 1 or column.shape != self.sma.shape:
                raise ValueError(f"Expected a one-dimensional {name} column matching sma.")
            kind = (
                "b"
                if name in ("valid", "q_at_bound")
                else "iu"
                if name in ("ndata", "nflag", "niter", "stop_code")
                else "f"
            )
            if column.dtype.kind not in kind:
                raise ValueError(f"Invalid {name} column type.")
            column.flags.writeable = False

    def __repr__(self) -> str:
        return f"KinemetryProfile(rings={len(self)}, valid={np.count_nonzero(self.valid)})"

    def __len__(self) -> int:
        return len(self.sma)

    def __iter__(self) -> Iterator[KinemetryRing]:
        """Yield the ellipses in profile order, including unsuccessful fits."""
        for index in range(len(self)):
            yield self[index]

    @overload
    def __getitem__(self, index: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, index: int | np.integer) -> KinemetryRing: ...

    @overload
    def __getitem__(self, index: slice | np.ndarray | list[int] | list[bool]) -> KinemetryProfile: ...

    def __getitem__(self, index: Any) -> Any:
        """Read a named column, individual ring or a one-dimensional selection."""
        if isinstance(index, str):
            return self._field(index)
        if isinstance(index, (int, np.integer)) and not isinstance(index, bool):
            i = int(index)
            if i < 0:
                i += len(self)
            if not 0 <= i < len(self):
                raise IndexError("Kinemetry ring out of range.")
            return KinemetryRing(**{key: scalar(getattr(self, key), i) for key in _NAMES}, _y_scale=self._y_scale)
        if self.sma[index].ndim != 1:
            raise IndexError("Choose a ring index or a one-dimensional selection.")
        return KinemetryProfile(**{key: getattr(self, key)[index] for key in _NAMES}, _y_scale=self._y_scale)

    def pa_offset_deg(self, reference: float, *, directed: bool = True) -> np.ndarray:
        """Measure signed changes from a reference angle, leaving invalid rows as NaN.

        Use a receding PA from a reliable ring for a directed difference
        in [-180, 180) degrees. Set directed=False for an undirected
        axis such as the cumulative gradient PA, giving [-90, 90).
        """
        angle = scalar_in_units(reference, "deg", "reference")
        period = 360.0 if directed else 180.0
        offset = (self.pa_deg - angle + period / 2) % period - period / 2
        return np.where(self.valid, offset, np.nan)

    def get_closest(self, sma: Any, *, valid_only: bool = False) -> KinemetryRing:
        """Select the nearest radius, optionally restricting the search to usable rings."""
        return self[closest_index(self.sma, sma, self.valid if valid_only else None)]

    def plot(self, ax: Axes, *, n: int = 361, **kwargs: Any) -> list[Line2D]:
        """Draw all usable rings on the input detector and return their line artists."""
        return [ring.plot(ax, n=n, **kwargs) for ring in self if ring.valid]
