"""Camera geometry shared by scientific projections and volume displays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from .arrays import increasing_edges, lengths_in_kpc, scalar_in_units

__all__ = ["Camera", "orientation_basis", "alignment_basis", "point_pixels"]


def point_pixels(delta: np.ndarray, axes: np.ndarray, size: np.ndarray, nx: int, ny: int) -> np.ndarray:
    """Assign centred points to a half-open orthographic detector.

    Parameters
    ----------
    delta, axes, size : ndarray
        Centred xyz points (N, 3), three orthonormal camera rows and positive
        detector width, height and depth in the same physical length unit.
    nx, ny : int
        Number of columns and rows.

    Returns
    -------
    ndarray
        Flat image indices or nx * ny for misses.

    Notes
    -----
    Each lower face is included and each upper face excluded. One extra
    bin retains clipped weights separately from the image.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.util.camera import point_pixels
    >>> point_pixels(np.array([[-1, 0, 0], [1, 0, 0]]), np.eye(3), np.full(3, 2), 2, 1).tolist()
    [0, 2]
    """
    local = delta @ axes.T
    keep = ((local >= -size / 2) & (local < size / 2)).all(axis=1)
    coords = (local[keep, :2] / size[:2] + 0.5) * (nx, ny)
    ix, iy = np.minimum(coords.astype(np.intp), (nx - 1, ny - 1)).T
    pixels = np.full(len(delta), nx * ny, dtype=np.intp)
    pixels[keep] = iy * nx + ix
    return pixels


# Ignore round-off at detector corners tangent to the circular aperture.
_DISK_LIMIT = 1 - 8 * np.finfo(float).eps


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


def orientation_basis(normal: Any, north: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the normal, horizontal and vertical unit vectors of a plane.

    Parameters
    ----------
    normal : array-like
        Finite nonzero three-vector perpendicular to the plane.
    north : array-like, optional
        Finite nonzero three-vector specifying up, distinct from the normal axis.

    Returns
    -------
    tuple of ndarray
        Three dimensionless Cartesian vectors of length three.

    Raises
    ------
    ValueError
        A direction is invalid or north is parallel to the normal.

    See Also
    --------
    Camera : Construct the physical projection using these directions.

    Notes
    -----
    The cross product of horizontal and vertical points along the normal.
    A supplied north vector sets the vertical direction by projection onto
    the plane. Without one, project the y axis or, near its poles, the z axis.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.util.camera import orientation_basis
    >>> normal, x, y = orientation_basis([1, 2, 3], north=[0, 0, 1])
    >>> np.testing.assert_allclose(np.cross(x, y), normal)
    """
    axis = _unit_vector(normal)
    if north is None:
        north = [0.0, 1.0, 0.0] if abs(axis[1]) < 0.999 else [0.0, 0.0, 1.0]
    horizontal = np.cross(_unit_vector(north), axis)
    if np.linalg.norm(horizontal) < 1e-12:
        raise ValueError("North must be distinct from the viewing axis.")
    horizontal = _unit_vector(horizontal)
    if abs(horizontal @ axis) > 8 * np.finfo(float).eps:
        horizontal = _unit_vector(horizontal - (axis @ horizontal) * axis)
    return axis, horizontal, np.cross(axis, horizontal)


def alignment_basis(normal: Any, up: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the historical AlignVec up convention for live and detached stellar measurements.

    Parameters
    ----------
    normal : array-like
        Nonzero vector defining the positive z direction in the new frame.
    up : array-like, optional
        Nonparallel direction whose projection defines the positive y axis.

    Returns
    -------
    tuple of ndarray
        Unit normal, horizontal and vertical, in the input frame.

    See Also
    --------
    orientation_basis : Specify a viewing direction and camera north.

    Notes
    -----
    Preserve the y reference except close to its poles, where the least
    aligned Cartesian direction fixes the in-plane angle. A camera can
    independently specify a different north through orientation_basis.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.util.camera import alignment_basis
    >>> z, x, y = alignment_basis([0, 1, 0])
    >>> np.testing.assert_array_equal(y, [1, 0, 0])
    >>> np.testing.assert_allclose(np.stack([x, y, z]) @ z, [0, 0, 1])
    """
    if up is None:
        axis = _unit_vector(normal)
        k = int(np.argmin(np.abs(axis))) if abs(axis[1]) > 1.0 - 1e-6 else 1
        up = np.eye(3)[k]
    return orientation_basis(normal, north=up)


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


def _disk_pixels(x: np.ndarray, y: np.ndarray, pixels: np.ndarray | None = None) -> np.ndarray:
    """Select pixels intersecting the unit disk with strictly positive area."""
    p = np.clip(0.0, x[:-1], x[1:])
    q = np.clip(0.0, y[:-1], y[1:])
    if pixels is not None:
        i, j = np.divmod(pixels, len(q))
        return p[i] ** 2 + q[j] ** 2 < _DISK_LIMIT
    return p[:, None] ** 2 + q[None, :] ** 2 < _DISK_LIMIT


def _disk_area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integrate the circular aperture analytically only along its rim."""
    valid = _disk_pixels(x, y)
    area = np.outer(np.diff(x), np.diff(y))
    area[~valid] = 0
    p = np.maximum(x[:-1] ** 2, x[1:] ** 2)
    q = np.maximum(y[:-1] ** 2, y[1:] ** 2)
    i, j = np.nonzero(valid & (p[:, None] + q[None, :] > 1))

    def primitive(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # Signed area from the origin to a detector corner. Split each
        # rectangle where its top meets the circle, then integrate sqrt(1-x²).
        a, b = np.abs(u), np.abs(v)
        limit = np.sqrt(1 - b * b)
        curved = (a * np.sqrt(1 - a * a) + np.arcsin(a) + b * limit - np.arccos(b)) / 2
        return np.sign(u * v) * np.where(a <= limit, a * b, curved)

    area[i, j] = (
        primitive(x[i + 1], y[j + 1]) - primitive(x[i], y[j + 1]) - primitive(x[i + 1], y[j]) + primitive(x[i], y[j])
    )
    if np.any(area[i, j] <= 0):
        raise ValueError("Unresolved fisheye rim pixels. Reduce the detector resolution.")
    return area


def _wide_directions(x: np.ndarray, y: np.ndarray, basis: np.ndarray, first: int, stop: int, sine: float) -> np.ndarray:
    """Transform a detector range. A zero aperture sine selects the panorama."""
    from .deps import _native_symbol

    kernel = _native_symbol("wide_directions")
    if kernel is not None:
        return kernel(x, y, basis, first, stop, sine)
    i, j = np.divmod(np.arange(first, stop), len(y) - 1)
    u, v = (x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2
    if not sine:
        radius = np.cos(v)
        h, t, z = radius * np.sin(u), np.sin(v), radius * np.cos(u)
    else:
        # For a clipped rim pixel whose center is outside, choose a point
        # between its closest point to the axis and its detector center.
        radius2 = u * u + v * v
        exterior = radius2 >= _DISK_LIMIT
        p = np.clip(0.0, x[i[exterior]], x[i[exterior] + 1])
        q = np.clip(0.0, y[j[exterior]], y[j[exterior] + 1])
        closest2 = p * p + q * q
        rim = closest2 < _DISK_LIMIT
        r = np.sqrt(closest2)
        f = np.divide(0.5 * (1 - r), np.sqrt(radius2[exterior]) - r, out=np.zeros_like(r), where=rim)
        u[exterior] = np.where(rim, p + (u[exterior] - p) * f, 0)
        v[exterior] = np.where(rim, q + (v[exterior] - q) * f, 0)
        sin2 = (u * u + v * v) * sine * sine
        radial = 2 * sine * np.sqrt(np.maximum(0, 1 - sin2))
        h, t, z = radial * u, radial * v, 1 - 2 * sin2
    return h[:, None] * basis[0] + t[:, None] * basis[1] + z[:, None] * basis[2]


def _central_pixel(size: int) -> np.ndarray:
    """Reproduce two global linspace edges even when a tile excludes the center."""
    i = size // 2
    return np.array([i, i + 1]) * (2 / size) - 1


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Camera:
    """Orthographic view of a slab centered on a physical xyz position.

    Bare lengths are in kpc. The projection runs along normal from the near
    face to the far face. Projected north points up. Width and resolution
    are horizontal, vertical pairs or scalars repeated for both axes.
    Pixel indices follow bin order (horizontal, vertical).

    Parameters
    ----------
    center : array-like
        Three coordinates at the slab centre in physical kpc.
    normal : array-like
        Finite nonzero viewing direction from near to far.
    width : scalar or pair
        Positive horizontal and vertical spans in kpc.
    depth : scalar
        Positive line-of-sight length in kpc.
    resolution : int or pair of int
        Positive horizontal and vertical pixel counts.
    north : array-like, optional
        Up direction, nonparallel to the viewing axis.

    Returns
    -------
    Camera
        A detector with physical edges, basis vectors and a finite ray per pixel.

    See Also
    --------
    project_grid : Integrate a gridded field on this detector.
    pynbodyext.viz.scene : Choose a representation before rendering.

    Notes
    -----
    For unit normal n, horizontal h is the normalized cross product
    north × n and vertical v = n × h. Pixel widths equal span divided by
    pixel count. The detector is centred at zero in its own coordinates.

    Examples
    --------
    >>> from pynbodyext.properties import Camera
    >>> cam = Camera([0, 0, 0], [0, 0, 1], (4, 2), 8, (8, 2))
    >>> tuple(len(edge) for edge in cam.edges)
    (9, 3)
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

    def subview(self, roi: Any, *, resolution: int | tuple[int, int]) -> Camera:
        """Resample a rectangle in this orthographic camera's detector plane.

        Pass (xmin, xmax, ymin, ymax) in parent coordinates. Bare lengths are
        kpc. The new (nx, ny) detector has its own local origin and the same
        orientation and line-of-sight depth. This operation traces no rays.
        """
        if self.projection != "orthographic":
            raise ValueError("A rectangular subview requires an orthographic camera.")
        region = _coordinates(roi, "kpc")
        if region.shape != (4,):
            raise ValueError("Supply (xmin, xmax, ymin, ymax) in parent detector coordinates.")
        x0, x1, y0, y1 = region
        x, y = self.edges
        if not (x[0] <= x0 < x1 <= x[-1] and y[0] <= y0 < y1 <= y[-1]):
            raise ValueError("Choose an increasing rectangle inside the parent detector.")
        center = self.center + (x0 + x1) * 0.5 * self.horizontal + (y0 + y1) * 0.5 * self.vertical
        # Using the input directions avoids normalizing the rounded basis twice.
        original = self.to_dict()
        return Camera(center, original["normal"], (x1 - x0, y1 - y0), self.depth, resolution, north=original["north"])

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

    @classmethod
    def panorama(
        cls, observer: Any, normal: Any, depth: Any, resolution: Any, *, north: Any = None, near: Any = 0.0
    ) -> Camera:
        """Cover the sphere in longitude and latitude around an observer.

        The normal points toward longitude and latitude zero. Horizontal
        edges span -pi to pi and vertical edges span -pi/2 to pi/2 in radians.
        The radial interval runs from near to near + depth, in kpc.
        """
        return cls._wide(observer, normal, north, depth, resolution, near, None)

    @classmethod
    def fisheye(
        cls,
        observer: Any,
        normal: Any,
        depth: Any,
        resolution: Any,
        *,
        fov: Any = 180.0,
        north: Any = None,
        near: Any = 0.0,
    ) -> Camera:
        """Use an equisolid-angle lens with a circular aperture of unit radius.

        The full angular diameter is in degrees unless supplied with units.
        Choose 180 for a hemisphere or 360 for the full sphere. At the rim
        every detector cell overlapping the disk gets one interior ray and
        its exact clipped solid angle. Excluded pixels have zero solid angle
        and finite placeholder rays. Check valid_pixels before using raw rays.
        """
        angle = _coordinates(fov, "deg")
        if angle.ndim or not 0 < angle <= 360 or 4 * np.sin(np.deg2rad(angle / 4)) ** 2 == 0:
            raise ValueError("Supply a resolvable fisheye field angle in (0, 360] degrees.")
        return cls._wide(observer, normal, north, depth, resolution, near, float(angle))

    @classmethod
    def _wide(
        cls, observer: Any, normal: Any, north: Any, depth: Any, resolution: Any, near: Any, fov: float | None
    ) -> Camera:
        _check_mask(near)
        distance = scalar_in_units(near, "kpc", "near")
        if distance < 0:
            raise ValueError("near must be nonnegative.")
        width = (2 * np.pi, np.pi) if fov is None else (2.0, 2.0)
        camera = cls.__new__(cls)
        camera._initialize(observer, normal, north, _pixels(width, resolution), depth, distance, fov=fov, wide=True)
        return camera

    def _initialize(
        self,
        center: Any,
        normal: Any,
        north: Any,
        edges: tuple[np.ndarray, np.ndarray],
        depth: Any,
        near: float | None,
        *,
        wide: bool = False,
        fov: float | None = None,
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
        axis, x, y = orientation_basis(normal, north)
        unit = "kpc" if near is None else "1"
        projection = "orthographic" if near is None else "perspective"
        if wide:
            # A nearly parallel north can lose orthogonality when taking
            # the first cross product. Complete the frame from its vertical.
            y = _unit_vector(y)
            x = np.cross(y, axis)
            projection = "panorama" if fov is None else "fisheye"
            unit = "rad" if fov is None else "1"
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
        object.__setattr__(self, "projection", projection)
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
        object.__setattr__(self, "_recipe", (*recipe, projection, fov) if wide else recipe)

    @property
    def fov(self) -> float:
        """Full angular diameter of a fisheye lens in degrees."""
        if self.projection != "fisheye":
            raise AttributeError("Only a fisheye camera has a circular field angle.")
        return float(self._recipe[8])

    @classmethod
    def _from_recipe(cls, recipe: tuple[Any, ...]) -> Camera:
        """Rebuild a physical view from compact, unit-normalized settings."""
        center, normal, north, width, resolution, depth, near, *lens = recipe
        if lens:
            projection, fov = lens
            if projection == "panorama" and fov is None and tuple(width) == (2 * np.pi, np.pi):
                return cls.panorama(center, normal, depth, resolution, north=north, near=near)
            if projection == "fisheye" and type(fov) in (int, float) and tuple(width) == (2.0, 2.0):
                return cls.fisheye(center, normal, depth, resolution, north=north, near=near, fov=fov)
            raise ValueError("Invalid wide-camera parameters.")
        if near is not None:
            near = scalar_in_units(near, "kpc", "near")
            if near < 0:
                raise ValueError("near must be nonnegative.")
        camera = cls.__new__(cls)
        camera._initialize(center, normal, north, _pixels(width, resolution), depth, near)
        return camera

    def to_dict(self) -> dict[str, Any]:
        """Return compact JSON-compatible parameters for exactly replaying these rays.

        Positions and depths are in kpc. Width gives the detector span in
        kpc for slabs, radians for panoramas, tangent coordinates for
        perspective, and aperture radii for fisheye. Fisheye fov is in degrees.
        The original normal and north avoid round-off from normalizing twice.
        """
        center, normal, north, width, resolution, depth, near = self._recipe[:7]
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
            **({"fov": self.fov} if self.projection == "fisheye" else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Camera:
        """Restore and validate parameters produced by to_dict."""
        keys = ("center", "normal", "north", "width", "resolution", "depth", "near")
        fish = isinstance(data, dict) and data.get("projection") == "fisheye"
        extra = {"fov"} if fish else set()
        if (
            not isinstance(data, dict)
            or data.keys() != {"version", "projection", *keys, *extra}
            or type(data["version"]) is not int
            or data["version"] != 1
        ):
            raise ValueError("Expected a version 1 camera description.")
        projection = "orthographic" if data["near"] is None else "perspective"
        wide = data["projection"] in ("panorama", "fisheye")
        if (wide and data["near"] is None) or (not wide and data["projection"] != projection):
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
        recipe = tuple(data[key] for key in keys)
        return cls._from_recipe((*recipe, data["projection"], data.get("fov")) if wide else recipe)

    @property
    def resolution(self) -> tuple[int, int]:
        """Return the horizontal and vertical pixel counts."""
        return len(self.edges[0]) - 1, len(self.edges[1]) - 1

    @property
    def valid_pixels(self) -> np.ndarray:
        """Pixels with nonzero detector area in horizontal, vertical order."""
        if self.projection == "fisheye":
            return _disk_pixels(*map(np.asarray, self.edges))
        return np.ones(self.resolution, dtype=bool)

    @property
    def solid_angle(self) -> SimArray:
        """Solid angle per radial pixel in sr, in horizontal, vertical order."""
        x, y = map(np.asarray, self.edges)
        if self.projection == "panorama":
            area = np.outer(np.diff(x), np.diff(np.sin(y)))
        elif self.projection == "fisheye":
            area = _disk_area(x, y) * (4 * np.sin(np.deg2rad(self.fov / 4)) ** 2)
        elif self.projection == "perspective":
            # Exact solid angle of a rectangular pixel in the tangent plane.
            primitive = np.arctan2(x[:, None] * y[None, :], np.sqrt(1 + x[:, None] ** 2 + y[None, :] ** 2))
            area = np.diff(np.diff(primitive, axis=0), axis=1)
        else:
            raise ValueError("Solid angles require a radial camera.")
        positive = area > 0
        if self.projection == "fisheye":
            positive |= ~self.valid_pixels
        if not np.all(positive):
            raise ValueError("Pixel solid angles are unresolved. Reduce the field of view or resolution.")
        return SimArray(area, "sr", copy=False)

    def rays(self, first: int = 0, stop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return near and far xyz endpoints in kpc for a C-order range of pixels."""
        nx, ny = self.resolution
        if stop is None:
            stop = nx * ny
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (first, stop)) or not (
            0 <= first <= stop <= nx * ny
        ):
            raise ValueError("Supply a valid integer range of pixels.")
        x, y = map(np.asarray, self.edges)
        wide = self.projection in ("panorama", "fisheye")
        if not wide:
            i, j = np.divmod(np.arange(int(first), int(stop)), ny)
            u, v = ((x[i] + x[i + 1]) / 2)[:, None], ((y[j] + y[j + 1]) / 2)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            if self.projection == "orthographic":
                pos = self.center + self.horizontal * u + self.vertical * v
                half = self.depth * self.normal / 2
                start, end = pos - half, pos + half
            else:
                if wide:
                    sine = float(np.sin(np.deg2rad(self.fov / 4))) if self.projection == "fisheye" else 0.0
                    basis = np.stack([self.horizontal, self.vertical, self.normal])
                    direction = _wide_directions(x, y, basis, int(first), int(stop), sine)
                    if sine:
                        # The kernel uses the optical axis for empty pixels. On
                        # even detectors that ray can leave a bounded mesh when
                        # all illuminated rays fit. Duplicate a real central ray
                        # instead, including for batches with no valid pixels.
                        axial = np.all(direction == self.normal, axis=1)
                        if np.any(axial):
                            a, b = map(_central_pixel, self._recipe[4])
                            direction[axial] = _wide_directions(a, b, basis, 0, 1, sine)[0]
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
        if self.projection != "orthographic":
            result["solid_angle"] = self.solid_angle
        if self.projection == "perspective":
            x, y = map(np.asarray, self.edges)
            result["angular_edges"] = tuple(SimArray(np.rad2deg(np.arctan(t)), "deg") for t in (x, y))
        elif self.projection == "panorama":
            result["angular_edges"] = tuple(e.in_units("deg") for e in self.edges)
            result["valid_pixels"] = self.valid_pixels
        elif self.projection == "fisheye":
            result.update(valid_pixels=self.valid_pixels, fov=SimArray(self.fov, "deg"))
        return result

    def metadata(self) -> dict[str, Any]:
        """Return unit-bearing geometry without allocating an array of rays."""
        result = self._plane()
        result.update(
            center=SimArray(self.center.copy(), "kpc"), depth=SimArray(self.depth, "kpc"), projection=self.projection
        )
        if self.projection != "orthographic":
            result.update(observer=result["center"], near=SimArray(self.near, "kpc"))
        return result


def _sky(normal: Any, north: Any, fov: Any, resolution: Any) -> dict[str, Any]:
    """Return the perspective directions and pixel geometry used by light cones."""
    camera = Camera.perspective([0, 0, 0], normal, fov, 1, resolution, north=north)
    x, y = map(np.asarray, camera.edges)
    u, v = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    return dict(directions=camera._directions(u[:, None, None], v[None, :, None]), **camera._plane())
