"""Camera geometry shared by scientific projections and volume displays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from .arrays import increasing_edges, lengths_in_kpc, scalar_in_units

__all__ = ["Camera"]


def _check_mask(value: Any) -> None:
    if np.ma.isMaskedArray(value) or isinstance(value, (list, tuple)) and any(np.ma.isMaskedArray(x) for x in value):
        raise ValueError("Camera parameters cannot be masked.")


def _coordinates(value: Any, unit: str | None = None) -> np.ndarray:
    _check_mask(value)
    if unit is not None:
        if unit == "kpc" and not isinstance(value, str) and not units.is_unit(value):
            return lengths_in_kpc(value).copy()
        if isinstance(value, (list, tuple)):
            value = [scalar_in_units(x, unit, "coordinate") for x in value]
        elif isinstance(value, str) or units.is_unit(value):
            value = scalar_in_units(value, unit, "coordinate")
        elif units.has_unit(value):
            value = value.in_units(unit)
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all() or np.any(np.abs(raw) > np.finfo(float).max):
        raise ValueError("Camera coordinates must be finite real numbers.")
    return np.array(raw, dtype=float)


def _unit_vector(vector: Any) -> np.ndarray:
    direction = _coordinates(vector)
    if direction.shape != (3,) or not np.any(direction):
        raise ValueError("Supply a nonzero xyz direction.")
    direction /= np.max(np.abs(direction))
    return direction / np.linalg.norm(direction)


def _camera(normal: Any, north: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = _unit_vector(normal)
    if north is None:
        north = [0.0, 1.0, 0.0] if abs(axis[1]) < 0.999 else [0.0, 0.0, 1.0]
    horizontal = np.cross(_unit_vector(north), axis)
    if np.linalg.norm(horizontal) < 1e-12:
        raise ValueError("North must be distinct from the viewing axis.")
    horizontal = _unit_vector(horizontal)
    return axis, horizontal, np.cross(axis, horizontal)


def _pixels(width: Any, resolution: Any) -> tuple[np.ndarray, np.ndarray]:
    w = _coordinates(width, "kpc")
    _check_mask(resolution)
    size = np.asarray(resolution)
    if w.ndim == 0:
        w = np.repeat(w, 2)
    if size.ndim == 0:
        size = np.repeat(size, 2)
    if w.shape != (2,) or size.shape != (2,) or size.dtype.kind not in "iu" or np.any(size <= 0) or np.any(w <= 0):
        raise ValueError("Supply positive widths and integer resolutions as scalars or pairs.")
    x = np.linspace(-w[0] / 2, w[0] / 2, int(size[0]) + 1)
    y = np.linspace(-w[1] / 2, w[1] / 2, int(size[1]) + 1)
    return increasing_edges(x, "horizontal"), increasing_edges(y, "vertical")


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Camera:
    """Orthographic view of a slab centered on a physical xyz position.

    Bare lengths are in kpc. The projection runs along normal from the near
    face to the far face. Projected north points up. Width and resolution
    are horizontal, vertical pairs or scalars repeated for both axes.
    Pixel indices follow bin order (horizontal, vertical).
    """

    axes: ClassVar[tuple[str, str]] = ("horizontal", "vertical")
    _viz_kind: ClassVar[str] = "camera_v1"
    edges: tuple[SimArray, SimArray]
    center: np.ndarray
    normal: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    depth: float
    near: float
    projection: str
    _recipe: tuple[Any, ...]

    def __init__(self, center: Any, normal: Any, width: Any, depth: Any, resolution: Any, *, north: Any = None) -> None:
        self._initialize(center, normal, north, _pixels(width, resolution), depth, None)

    @classmethod
    def perspective(
        cls, observer: Any, normal: Any, fov: Any, depth: Any, resolution: Any, *, north: Any = None, near: Any = 0.0
    ) -> Camera:
        """Use the observer as center and trace radial distances from near to near + depth.

        The full horizontal and vertical field angles are in degrees unless
        specified otherwise. Pixels are uniform in tangent-plane coordinates.
        """
        angles = _coordinates(fov, "deg")
        if not np.all((angles > 0) & (angles < 180)):
            raise ValueError("Supply one or two positive field angles below 180 degrees.")
        edges = _pixels(2 * np.tan(np.deg2rad(angles) / 2), resolution)
        _check_mask(near)
        distance = scalar_in_units(near, "kpc", "near")
        if distance < 0:
            raise ValueError("near must be nonnegative.")
        camera = cls.__new__(cls)
        camera._initialize(observer, normal, north, edges, depth, distance)
        return camera

    def _initialize(
        self, center: Any, normal: Any, north: Any, edges: tuple[np.ndarray, np.ndarray], depth: Any, near: float | None
    ) -> None:
        point = _coordinates(center, "kpc")
        if point.shape != (3,):
            raise ValueError("Supply a single xyz position.")
        _check_mask(depth)
        length = scalar_in_units(depth, "kpc", "depth")
        if length <= 0:
            raise ValueError("depth must be positive.")
        if near is not None and not near < near + length < np.inf:
            raise ValueError("The far distance must be finite and greater than near.")
        axis, x, y = _camera(normal, north)
        unit = "kpc" if near is None else "1"
        bounds = (SimArray(edges[0], unit), SimArray(edges[1], unit))
        for array in (point, axis, x, y, *bounds):
            array.flags.writeable = False
        object.__setattr__(self, "center", point)
        object.__setattr__(self, "normal", axis)
        object.__setattr__(self, "horizontal", x)
        object.__setattr__(self, "vertical", y)
        object.__setattr__(self, "edges", bounds)
        object.__setattr__(self, "depth", length)
        object.__setattr__(self, "near", 0.0 if near is None else near)
        object.__setattr__(self, "projection", "orthographic" if near is None else "perspective")
        # Preserve the input directions before normalization. Re-orthogonalizing
        # a rounded basis can move a ray to the other side of a cell face.
        recipe = (
            tuple(point.tolist()),
            tuple(_coordinates(normal).tolist()),
            None if north is None else tuple(_coordinates(north).tolist()),
            tuple(2 * float(edge[-1]) for edge in edges),
            self.resolution,
            length,
            near,
        )
        object.__setattr__(self, "_recipe", recipe)

    @classmethod
    def _from_recipe(cls, recipe: tuple[Any, ...]) -> Camera:
        """Rebuild a physical view from compact, unit-normalized settings."""
        center, normal, north, width, resolution, depth, near = recipe
        if near is not None:
            near = scalar_in_units(near, "kpc", "near")
            if near < 0:
                raise ValueError("near must be nonnegative.")
        camera = cls.__new__(cls)
        camera._initialize(center, normal, north, _pixels(width, resolution), depth, near)
        return camera

    def to_dict(self) -> dict[str, Any]:
        """Return compact JSON-compatible parameters for exactly replaying these rays.

        Positions and depths are in kpc. Width is the physical span for a slab
        and the dimensionless tangent-plane span for a perspective view.
        The original normal and north avoid round-off from normalizing twice.
        """
        center, normal, north, width, resolution, depth, near = self._recipe
        return {
            "version": 1,
            "projection": self.projection,
            "center": center,
            "normal": normal,
            "north": north,
            "width": width,
            "resolution": resolution,
            "depth": depth,
            "near": near,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Camera:
        """Restore and validate parameters produced by to_dict."""
        keys = ("center", "normal", "north", "width", "resolution", "depth", "near")
        if (
            not isinstance(data, dict)
            or data.keys() != {"version", "projection", *keys}
            or type(data["version"]) is not int
            or data["version"] != 1
        ):
            raise ValueError("Expected a version 1 camera description.")
        projection = "orthographic" if data["near"] is None else "perspective"
        if data["projection"] != projection:
            raise ValueError("Camera projection does not match its near distance.")
        # Mixed Boolean / numeric lists otherwise silently become numbers
        # during NumPy conversion. Only accept the normalized JSON shape.
        for key, size in (("center", 3), ("normal", 3), ("north", 3), ("width", 2), ("resolution", 2)):
            value = data[key]
            if value is None and key == "north":
                continue
            if (
                not isinstance(value, (list, tuple))
                or len(value) != size
                or any(type(x) not in (int, float) for x in value)
            ):
                raise ValueError(f"Expected {size} numbers for camera {key}.")
        if type(data["depth"]) not in (int, float) or (
            data["near"] is not None and type(data["near"]) not in (int, float)
        ):
            raise ValueError("Expected numeric camera distances in kpc.")
        return cls._from_recipe(tuple(data[key] for key in keys))

    @property
    def resolution(self) -> tuple[int, int]:
        """Return the horizontal and vertical pixel counts."""
        return len(self.edges[0]) - 1, len(self.edges[1]) - 1

    def rays(self, first: int = 0, stop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return near and far xyz endpoints in kpc for a C-order range of pixels."""
        nx, ny = self.resolution
        if stop is None:
            stop = nx * ny
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (first, stop)) or not (
            0 <= first <= stop <= nx * ny
        ):
            raise ValueError("Supply a valid integer range of pixels.")
        i, j = np.divmod(np.arange(int(first), int(stop)), ny)
        x, y = map(np.asarray, self.edges)
        u, v = ((x[i] + x[i + 1]) / 2)[:, None], ((y[j] + y[j + 1]) / 2)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            if self.projection == "orthographic":
                pos = self.center + self.horizontal * u + self.vertical * v
                half = self.depth * self.normal / 2
                start, end = pos - half, pos + half
            else:
                direction = self._directions(u, v)
                start = self.center + self.near * direction
                end = self.center + (self.near + self.depth) * direction
            distances = np.linalg.norm(end - start, axis=1)
        if not np.all((distances > 0) & np.isfinite(distances)):
            raise ValueError("Ray endpoints must be distinct with finite separation. Recenter or rescale the geometry.")
        return start, end

    def _directions(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        direction = self.normal + self.horizontal * u + self.vertical * v
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        return direction

    def _plane(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "axes": self.axes,
            "edges": tuple(e.copy() for e in self.edges),
            "normal": self.normal.copy(),
            "horizontal": self.horizontal.copy(),
            "vertical": self.vertical.copy(),
        }
        if self.projection == "perspective":
            x, y = map(np.asarray, self.edges)
            # Exact solid angle of a rectangular pixel in the tangent plane.
            primitive = np.arctan2(x[:, None] * y[None, :], np.sqrt(1 + x[:, None] ** 2 + y[None, :] ** 2))
            solid_angle = np.diff(np.diff(primitive, axis=0), axis=1)
            if not np.all(solid_angle > 0):
                raise ValueError("Pixel solid angles are unresolved. Reduce the field of view or resolution.")
            result["solid_angle"] = SimArray(solid_angle, "sr")
            result["angular_edges"] = tuple(SimArray(np.rad2deg(np.arctan(t)), "deg") for t in (x, y))
        return result

    def metadata(self) -> dict[str, Any]:
        """Return unit-bearing geometry without allocating an array of rays."""
        result = self._plane()
        result.update(
            center=SimArray(self.center.copy(), "kpc"), depth=SimArray(self.depth, "kpc"), projection=self.projection
        )
        if self.projection == "perspective":
            result.update(observer=result["center"], near=SimArray(self.near, "kpc"))
        return result


def _sky(normal: Any, north: Any, fov: Any, resolution: Any) -> dict[str, Any]:
    """Return the perspective directions and pixel geometry used by light cones."""
    camera = Camera.perspective([0, 0, 0], normal, fov, 1, resolution, north=north)
    x, y = map(np.asarray, camera.edges)
    u, v = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    return dict(directions=camera._directions(u[:, None, None], v[None, :, None]), **camera._plane())
