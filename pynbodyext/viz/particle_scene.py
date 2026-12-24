"""Compose display-only particle layers with a common orthographic detector."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.imaging.image import RGBImage
from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.util.arrays import array_unit_source, lengths_in_kpc, physical_quantity
from pynbodyext.util.camera import Camera

from .effects import _Backend, _use_gpu

_Cuts = Mapping[str, tuple[float, float]]


def _ranges(cuts: _Cuts | None) -> dict[str, tuple[float, float]]:
    if cuts is None:
        return {}
    if not isinstance(cuts, Mapping):
        raise ValueError("Supply field filters as a mapping of names to pairs.")
    result = {}
    for name, bounds in cuts.items():
        if units.has_unit(array_unit_source(bounds)):
            raise ValueError("Use bare filter limits in the physical column scale.")
        pair = _values(bounds, None, "filter")
        if not isinstance(name, str) or not name or pair.shape != (2,) or pair[0] >= pair[1]:
            raise ValueError("Each field filter needs a name and increasing bounds.")
        result[name] = (float(pair[0]), float(pair[1]))
    return result


def _values(value: Any, unit: str | None, name: str) -> np.ndarray:
    if np.ma.is_masked(value):
        raise ValueError(f"Masked {name} values require an explicit selection.")
    value = array_unit_source(value)
    if units.has_unit(value):
        if unit is not None:
            value = value.in_units(unit)
        else:
            value = physical_quantity(value, value.conversion_context())
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Supply finite real values for {name}.")
    return a.astype(float, copy=False)


def _column(source: Any, name: str | None, n: int, unit: str | None) -> np.ndarray:
    if name is None:
        return np.ones(n)
    values = _values(source[name], unit, name)
    if values.shape != (n,) or np.any(values < 0):
        raise ValueError(f"Supply one nonnegative {name} per particle.")
    return values


def _lookup(cmap: Any, q: np.ndarray) -> np.ndarray:
    if isinstance(cmap, str) or callable(cmap):
        from pynbodyext.plot.image import get_cmap

        return np.asarray(get_cmap(cmap)(q))[:, :3]
    table = _values(cmap, "1", "colour table")
    if table.ndim != 2 or table.shape[1] != 3 or len(table) < 2 or np.any((table < 0) | (table > 1)):
        raise ValueError("Supply at least two RGB rows in [0, 1].")
    x = np.linspace(0, 1, len(table))
    return np.column_stack([np.interp(q, x, channel) for channel in table.T])


@dataclass(frozen=True, eq=False)
class _Layer:
    source: Any
    smooth: Any
    intensity: str | None
    color: Any
    cmap: Any
    scale: str
    limits: tuple[float, float] | None
    brightness: float
    weight: str | None
    intensity_unit: str | None
    color_unit: str | None

    def calibration(self) -> tuple[Any, ...]:
        """Compare layer settings without gathering any local particle rows."""
        color = self.color
        if not isinstance(color, str):
            color = tuple(_values(color, "1", "RGB")) if np.shape(color) == (3,) else "per-row RGB"
        h = self.smooth
        if h is not None and not isinstance(h, str):
            h = "per-row h" if np.ndim(h) else float(lengths_in_kpc(h))
        palette = self.cmap
        if not isinstance(palette, str):
            table = _lookup(palette, np.linspace(0, 1, 256)) if callable(palette) else _values(palette, "1", "cmap")
            palette = hashlib.sha256(np.asarray(table, dtype="<f8").tobytes()).hexdigest()
        return (
            self.intensity,
            self.intensity_unit,
            self.weight,
            self.brightness,
            h,
            color,
            self.color_unit,
            self.scale,
            self.limits,
            palette,
        )

    def blocks(self) -> Iterator[Any]:
        if isinstance(self.source, (SimSnap, Mapping)):
            yield self.source
        elif callable(self.source):
            if self.smooth is not None and not isinstance(self.smooth, str) and np.ndim(self.smooth):
                raise ValueError("Use a smoothing field name or scalar length for blocks.")
            if not isinstance(self.color, str) and np.shape(self.color) != (3,):
                raise ValueError("Use a colour field name or constant RGB for blocks.")
            yield from self.source()
        else:
            raise TypeError("Supply a snapshot, column mapping or zero-argument block factory.")

    def colours(self, source: Any, n: int, fixed: bool) -> np.ndarray:
        if isinstance(self.color, str):
            column = source[self.color]
            values = _values(column, "1" if np.ndim(column) == 2 else self.color_unit, self.color)
            if values.shape == (n,):
                if fixed and self.limits is None:
                    raise ValueError("Set shared limits for scalar colours across blocks and ranks.")
                if self.scale == "log" and np.any(values <= 0):
                    raise ValueError("Logarithmic particle colours require positive samples.")
                if self.limits is None:
                    lo, hi = (values.min(), values.max()) if n else (1.0, 2.0)
                else:
                    lo, hi = self.limits
                if self.scale == "log":
                    values = np.log(values)
                    lo, hi = np.log([lo, hi])
                q = np.full(n, 0.5) if hi == lo else np.clip((values - lo) / (hi - lo), 0, 1)
                return _lookup(self.cmap, q)
        else:
            values = _values(self.color, "1", "RGB")
            if values.shape == (3,):
                values = np.broadcast_to(values, (n, 3))
        if self.limits is not None or self.scale != "linear" or self.color_unit is not None:
            raise ValueError("Only scalar colour fields accept limits, scale and color_unit.")
        if values.shape != (n, 3) or np.any((values < 0) | (values > 1)):
            raise ValueError("Supply an RGB triple or an (N, 3) RGB array in [0, 1].")
        return values

    def data(
        self, source: Any, radius: float, fixed: bool, cuts: _Cuts
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        xyz = lengths_in_kpc(source["pos"])
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Supply particle positions with shape (N, 3).")
        n = len(xyz)
        unit = self.intensity_unit or ("Msol" if self.intensity == "mass" else None)
        intensity = _column(source, self.intensity, n, unit) * _column(source, self.weight, n, "1")
        signal = self.colours(source, n, fixed) * (intensity * self.brightness)[:, None]
        for name, (lo, hi) in cuts.items():
            values = _values(source[name], None, name)
            if values.shape != (n,):
                raise ValueError(f"Filter {name} requires one scalar per particle.")
            signal[(values < lo) | (values >= hi)] = 0
        if not np.isfinite(signal).all():
            raise ValueError("Particle signals must remain finite.")
        if self.smooth is None:
            h = np.full(n, radius) if radius else None
        else:
            h = lengths_in_kpc(source[self.smooth] if isinstance(self.smooth, str) else self.smooth)
            if np.any(h <= 0) or h.shape not in ((), (n,)):
                raise ValueError("Supply positive smoothing lengths, scalar or one per particle.")
            h = np.hypot(np.broadcast_to(h, (n,)), radius)
        return xyz, signal, h


@dataclass(frozen=True, eq=False)
class ParticleScene:
    """Preview one or more coloured particle populations on an orthographic camera.

    Attributes
    ----------
    layers : tuple
        Layer descriptions created by particles(). Inputs are borrowed and read at projection time.

    See Also
    --------
    particles : Configure the first layer.
    particle_preview : Project one mass column.

    Notes
    -----
    Colour is assigned before projection. Linear channels can exceed unity.
    Display brightness does not measure luminosity or gas attenuation.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> points = {"pos": [[0, 0, 0]], "mass": [2]}
    >>> scene = viz.particles(points, color=(1, 0, 0)).add(points, color=(0, 1, 0))
    >>> camera = viz.Camera((0, 0, 0), (0, 0, 1), 1, 1, 1)
    >>> assert scene.linear(camera).tolist() == [[[2.0, 2.0, 0.0]]]
    """

    layers: tuple[_Layer, ...]

    def add(self, source: Any, **options: Any) -> Self:
        """Return a new scene with another population configured as in particles()."""
        return type(self)(self.layers + particles(source, **options).layers)

    def linear(
        self,
        camera: Camera,
        *,
        min_radius_px: float = 0.0,
        backend: _Backend = "numpy",
        multiresolution: bool = False,
        comm: Any = None,
        cuts: _Cuts | None = None,
    ) -> np.ndarray:
        """Sum the three unbounded display signals per square kpc in [y, x, channel] order.

        Supply an orthographic camera. Set min_radius_px to combine that many
        larger pixel widths in quadrature with each smoothing length. A point
        then uses this length directly. Choose numpy, gpu or auto for backend.
        Set multiresolution=True to interpolate broad kernels from coarser grids.
        Supply cuts as field names mapped to [low, high) bounds in native
        physical column units. Each layer must supply these scalar fields.
        The cuts mask contributions after colour calibration.

        With an MPI communicator, all ranks provide disjoint rows in matching
        physical units with identical camera, scales and layer settings. Every
        rank receives the sum. Fail together before the buffer collective if
        any rank cannot read or render its local rows.
        """
        if comm is None:
            return self._local(camera, min_radius_px, backend, multiresolution, False, _ranges(cuts))

        # Use mpi4py's object collective only for the small control message.
        # In particular, a rank with bad source data must not leave peers waiting.
        try:
            filters = _ranges(cuts)
            local = self._local(camera, min_radius_px, backend, multiresolution, True, filters)
            result = np.empty_like(local)
            calibration = tuple(layer.calibration() for layer in self.layers)
            settings = (camera.to_dict(), float(min_radius_px), multiresolution, filters, calibration)
            error = None
        except Exception as exc:
            settings = None
            error = f"{type(exc).__name__}: {exc}"
        summaries = comm.allgather((error, settings))
        for rank, (failure, _) in enumerate(summaries):
            if failure:
                raise ValueError(f"Particle projection failed on rank {rank}: {failure}")
        if any(config != settings for _, config in summaries):
            raise ValueError("Use the same camera and sampling settings on all ranks.")
        comm.Allreduce(local, result)
        if not np.isfinite(result).all():
            raise ValueError("The distributed signal exceeds the display range.")
        return result

    def _local(
        self,
        camera: Camera,
        min_radius_px: float,
        backend: _Backend,
        multiresolution: bool,
        distributed: bool,
        cuts: _Cuts,
    ) -> np.ndarray:
        from ._particle_projection import project_rgb

        if not isinstance(camera, Camera) or camera.projection != "orthographic":
            raise ValueError("Use an orthographic camera for a particle preview.")
        _use_gpu(backend)
        if not isinstance(multiresolution, bool):
            raise ValueError("multiresolution must be a boolean.")
        radius = _number(min_radius_px, "min_radius_px", allow_zero=True) * max(
            float(np.ptp(np.asarray(edge))) / n for edge, n in zip(camera.edges, camera.resolution, strict=True)
        )
        nx, ny = camera.resolution
        out = np.zeros((ny, nx, 3))
        for layer in self.layers:
            for block in layer.blocks():
                xyz, signal, smooth = layer.data(block, radius, distributed or callable(layer.source), cuts)
                out += project_rgb(camera, xyz, signal, smooth, backend=backend, multiresolution=multiresolution)
        if not np.isfinite(out).all():
            raise ValueError("The summed signal exceeds the display range.")
        return out

    def preview(self, camera: Camera, *, exposure: float = 1.0, **options: Any) -> np.ndarray:
        """Apply 1 - exp(-exposure * linear) once, returning bounded [y, x, RGB] floats.

        Pass the same camera and options as linear(). Use a fixed positive
        exposure across frames to preserve the brightness mapping.
        """
        raw = self.linear(camera, **options)
        return -np.expm1(-_number(exposure, "exposure") * raw)

    def image(self, camera: Camera, **options: Any) -> RGBImage:
        """Return preview pixels with the camera bounds for registered panel display."""
        pixels = self.preview(camera, **options)
        return RGBImage(
            pixels,
            x_edges=camera.edges[0],
            y_edges=camera.edges[1],
            x_units="kpc",
            y_units="kpc",
            x_label="horizontal",
            y_label="vertical",
        )


def particles(
    source: Any,
    *,
    smooth: Any = None,
    intensity: str | None = "mass",
    color: Any = (1.0, 1.0, 1.0),
    cmap: Any = "viridis",
    scale: str = "linear",
    limits: tuple[float, float] | None = None,
    brightness: float = 1.0,
    weight: str | None = None,
    intensity_unit: str | None = None,
    color_unit: str | None = None,
) -> ParticleScene:
    """Assign colour before projection for a display-only particle population.

    Parameters
    ----------
    source : SimSnap, mapping or zero-argument callable
        Selected family or aligned columns including pos in physical kpc, shape (N, 3).
        For streaming, supply a factory yielding such blocks afresh per projection.
        Use common units and explicit colour limits across blocks and ranks.
    smooth : str, float or array_like, optional
        Field name or positive length in kpc. Omit for point assignment.
    intensity : str or None
        Nonnegative field, default mass in Msol. None gives each particle unit intensity.
    color : str or array_like
        Scalar field name, RGB field name, constant triple or (N, 3) colours in [0, 1].
    cmap : str or array_like
        Registered colour map or a table of RGB rows sampled linearly.
    scale : {'linear', 'log'}
        Interpolate scalar colours in linear or positive logarithmic values.
    limits : pair of floats, optional
        Clip scalar colours at fixed bounds before lookup. Otherwise use the full
        source range and map a constant field to the midpoint.
    brightness : float
        Nonnegative multiplier for this layer. Default 1.
    weight : str, optional
        Dimensionless nonnegative factor per particle, e.g. a fade weight.
    intensity_unit, color_unit : str, optional
        Convert the respective scalar field before use. Bare arrays already use
        these units. Otherwise retain physical column scales except for mass.

    Returns
    -------
    ParticleScene
        A borrowed population with independent settings for additional layers.

    See Also
    --------
    particle_preview : Project scalar mass.
    bivariate : Colour already projected fields.

    Notes
    -----
    Use physical positions in a common unwrapped frame. The projected spline
    has support 2h. Depth clips particle centres, including the near plane and
    excluding the far plane. A colour mixture cannot recover a temperature distribution.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> gas = {"pos": [[0, 0, 0]], "mass": [1], "temp": [1e5]}
    >>> c = viz.Camera((0, 0, 0), (0, 0, 1), 1, 1, 4)
    >>> s = viz.particles(gas, color="temp", limits=(1e4, 1e6), scale="log")
    >>> assert s.preview(c).shape == (4, 4, 3)
    """
    if scale not in ("linear", "log"):
        raise ValueError("Choose a linear or log colour scale.")
    if limits is not None:
        if color_unit is None and units.has_unit(array_unit_source(limits)):
            raise ValueError("Supply color_unit for tagged limits or use bare values in the field scale.")
        bounds = _values(limits, color_unit, "limits")
        if bounds.shape != (2,) or bounds[0] >= bounds[1] or (scale == "log" and bounds[0] <= 0):
            raise ValueError("Choose increasing limits, positive when logarithmic.")
        limits = (float(bounds[0]), float(bounds[1]))
    factor = _number(brightness, "brightness", allow_zero=True)
    layer = _Layer(source, smooth, intensity, color, cmap, scale, limits, factor, weight, intensity_unit, color_unit)
    return ParticleScene((layer,))
