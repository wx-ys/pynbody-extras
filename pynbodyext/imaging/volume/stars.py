"""Unresolved stellar sources and their foreground gas attenuation."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
from pynbody.analysis.luminosity import SSPTable
from pynbody.snapshot import SimSnap

from pynbodyext.util.arrays import lengths_in_kpc, physical_quantity
from pynbodyext.util.camera import Camera, _disk_pixels

from . import transfer as _transfer
from .populations import population_rgb
from .transfer import _Color, _color, _convert, _quantity, _Value


@dataclass(frozen=True, slots=True)
class _Sources:
    pixel: np.ndarray
    depth: np.ndarray
    rgb: np.ndarray

    def add(
        self,
        first: int,
        image: np.ndarray,
        lengths: np.ndarray,
        offsets: np.ndarray,
        opacity: np.ndarray,
        entry: np.ndarray | None,
    ) -> None:
        """Evaluate each source's optical depth within its own ray, including partial cells."""
        low, high = np.searchsorted(self.pixel, [first, first + len(image)])
        if low == high:
            return
        pixel, depth, rgb = self.pixel[low:high], self.depth[low:high], self.rgb[low:high]
        kernel = _transfer._volume_kernel("stellar_light")
        light = None if kernel is None else kernel(first, pixel, depth, rgb, lengths, offsets, opacity, entry)
        if light is None:
            _Sources(pixel, depth, rgb)._add_numpy(first, image, lengths, offsets, opacity, entry)
        else:
            image += light
        if not np.isfinite(image).all():
            raise ValueError("Stellar intensities must remain finite.")

    def _add_numpy(
        self,
        first: int,
        image: np.ndarray,
        lengths: np.ndarray,
        offsets: np.ndarray,
        opacity: np.ndarray,
        entry: np.ndarray | None,
    ) -> None:
        """Apply the selected batch when the optional stellar kernel is unavailable."""
        # Prefix sums start afresh in each occupied pixel. A very opaque ray
        # cannot erase small optical depths on its neighbours by cancellation.
        pixels, starts = np.unique(self.pixel, return_index=True)
        boundaries = np.append(starts, len(self.pixel))
        for i, pixel in enumerate(pixels):
            row = pixel - first
            sources = slice(boundaries[i], boundaries[i + 1])
            left, right = offsets[row : row + 2]
            light = self.rgb[sources]
            if left < right:
                dl = lengths[left:right]
                edges = np.concatenate(([0.0], np.cumsum(dl)))
                d = self.depth[sources]
                if entry is not None:
                    d = d - entry[row]
                coeff = opacity[left:right].reshape(len(dl), -1)
                with np.errstate(over="ignore"):
                    optical = np.cumsum(dl[:, None] * coeff, axis=0)
                if not np.isfinite(optical).all():
                    raise ValueError("Stellar optical depths must remain finite.")
                tau = np.column_stack([np.interp(d, edges, np.r_[0.0, band]) for band in optical.T])
                light = light * np.exp(-tau)
            image[row] += light.sum(axis=0)


class StellarLayer:
    """Detached point sources with positions in kpc and intrinsic linear RGB.

    Parameters
    ----------
    positions : array_like
        Finite physical xyz coordinates in kpc with shape (N, 3).
    rgb : array_like
        Nonnegative intrinsic detector signals of shape (N, 3).

    Returns
    -------
    StellarLayer
        Detached read-only source arrays in matching row order.

    See Also
    --------
    population_rgb : Synthesize intrinsic population luminosities.

    Notes
    -----
    Give the desired unattenuated detector signal per star. The camera
    distributes it bilinearly across adjacent pixel centers, conserving
    the signal of sources inside the field, including at image edges.
    Positions outside the field or depth are omitted. Supply periodic
    images explicitly if needed. No distance dimming is applied.

    Gas absorption depends on the depth of each source. Use compatible signal units
    for stellar and gas contributions.

    Examples
    --------
    Verify the layer keeps a detached copy of the input intensities.

    >>> from pynbodyext.imaging.volume import StellarLayer
    >>> import numpy as np
    >>> a = np.array([[1.0, 0.0, 0.0]])
    >>> s = StellarLayer([[0, 0, 0]], a)
    >>> a[0, 0] = 2
    >>> assert s.rgb[0, 0] == 1 and not s.rgb.flags.writeable
    """

    def __init__(self, positions: Any, rgb: Any) -> None:
        xyz = lengths_in_kpc(positions)
        light = np.asarray(rgb)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or light.shape != xyz.shape or light.dtype.kind not in "iuf":
            raise ValueError("Supply matching (n, 3) positions and RGB arrays.")
        if np.ma.is_masked(rgb) or not np.isfinite(light).all() or (light < 0).any():
            raise ValueError("Supply finite nonnegative stellar intensities.")
        self.positions = xyz.copy()
        self.rgb = light.astype(float, copy=True)
        self.positions.flags.writeable = self.rgb.flags.writeable = False

    @classmethod
    def from_stars(
        cls,
        stars: Any,
        *,
        reference: _Value,
        weight_field: str = "mass",
        color: _Color = "white",
        strength: float = 1.0,
    ) -> Self:
        """Scale a color by strength times the selected weight divided by reference.

        Pass a stellar family and a positive reference, for example
        reference="1e5 Msol". A mass-based proxy does not give luminosity.
        """
        reference = _quantity(reference, "reference", positive=True)
        tint = _color(color)
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("Stellar strength must be finite and nonnegative.")
        if isinstance(stars, SimSnap) and len(stars) == 0:
            return cls(np.empty((0, 3)), np.empty((0, 3)))
        field = stars[weight_field]
        if np.ndim(field) != 1 or np.ma.is_masked(field) or np.asarray(field).dtype.kind not in "iuf":
            raise ValueError("Supply one real unmasked weight per star.")
        if hasattr(field, "conversion_context"):
            field = physical_quantity(field, field.conversion_context())
        scale = _convert(reference, field, weight_field, positive=True)
        weight = np.asarray(field, dtype=float)
        if not np.isfinite(weight).all() or np.any(weight < 0):
            raise ValueError("Stellar weights must be finite and nonnegative.")
        return cls(stars["pos"], (weight / scale * strength)[:, None] * tint)

    @classmethod
    def from_population(
        cls,
        stars: Any,
        *,
        reference: _Value,
        age: Any = "age",
        metallicity: Any = "metals",
        initial_mass: Any = "massform",
        bands: Sequence[str] = ("i", "r", "g"),
        table: SSPTable | None = None,
        bounds: Literal["clip", "raise"] = "clip",
    ) -> Self:
        """Normalize intrinsic AB luminosity densities by one shared reference.

        Supply field names or aligned arrays of age (yr), metal mass fraction
        and mass at birth (Msol). Supply actual ages rather than formation
        times. A bare reference is in erg/s/Hz. See population_rgb for the
        returned channel order and handling of table boundaries.
        """
        reference = _quantity(reference, "reference", positive=True)
        if isinstance(stars, SimSnap) and len(stars) == 0:
            return cls(np.empty((0, 3)), np.empty((0, 3)))

        def values(field: Any) -> Any:
            return stars[field] if isinstance(field, str) else field

        light = population_rgb(
            values(age), values(metallicity), values(initial_mass), bands=bands, table=table, bounds=bounds
        )
        scale = _convert(reference, light, "spectral luminosity", positive=True)
        return cls(stars["pos"], np.asarray(light) / scale)

    def _project(self, camera: Camera) -> _Sources:
        relative = self.positions - camera.center
        z = relative @ camera.normal
        x = relative @ camera.horizontal
        y = relative @ camera.vertical
        if camera.projection == "perspective":
            depth = np.linalg.norm(relative, axis=1) - camera.near
            x = np.divide(x, z, out=np.full_like(x, np.inf), where=z > 0)
            y = np.divide(y, z, out=np.full_like(y, np.inf), where=z > 0)
        elif camera.projection in ("panorama", "fisheye"):
            distance = np.linalg.norm(relative, axis=1)
            depth = np.where(distance > 0, distance - camera.near, -np.inf)
            precision = 8 * np.finfo(float).eps
            if camera.projection == "panorama":
                horizontal = np.hypot(x, z)
                # Longitude is undefined at a pole. Use the central meridian.
                x = np.where(horizontal > precision * distance, np.arctan2(x, z), 0)
                y = np.arctan2(y, horizontal)
            else:
                transverse = np.hypot(x, y)
                transverse[transverse <= precision * distance] = 0
                angle = np.arctan2(transverse, z)
                limit = np.deg2rad(camera.fov / 2)
                # Include the exact rim despite projection round-off.
                depth[angle > limit + precision] = -np.inf
                radius = np.sin(np.minimum(angle, limit) / 2) / np.sin(limit / 2)
                # The antipode of a 360-degree lens lies anywhere on the rim.
                # Choose the positive horizontal axis for a deterministic image.
                x = radius * np.divide(x, transverse, out=np.ones_like(x), where=transverse > 0)
                y = radius * np.divide(y, transverse, out=np.zeros_like(y), where=transverse > 0)
        else:
            depth = z + camera.depth / 2
        nx, ny = camera.resolution
        u, v = map(np.asarray, camera.edges)
        valid = (depth >= 0) & (depth <= camera.depth) & (x >= u[0]) & (x <= u[-1]) & (y >= v[0]) & (y <= v[-1])
        x = (x[valid] - u[0]) * nx / (u[-1] - u[0]) - 0.5
        x = x % nx if camera.projection == "panorama" else np.clip(x, 0, nx - 1)
        y = np.clip((y[valid] - v[0]) * ny / (v[-1] - v[0]) - 0.5, 0, ny - 1)
        i, j = x.astype(np.intp), y.astype(np.intp)
        dx, dy = x - i, y - j
        weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        part, star = np.nonzero(weights > 0)
        columns = i[star] + part % 2
        if camera.projection == "panorama":
            columns %= nx
        pixels = columns * ny + j[star] + part // 2
        fraction = weights[part, star]
        if camera.projection == "fisheye":
            # Redistribute each source's bilinear footprint over the aperture.
            keep = _disk_pixels(u, v, pixels)
            pixels, star, fraction = pixels[keep], star[keep], fraction[keep]
            fraction /= np.bincount(star, weights=fraction)[star]
        order = np.argsort(pixels, kind="stable")
        light = self.rgb[valid][star] * fraction[:, None]
        return _Sources(pixels[order], depth[valid][star][order], light[order])
