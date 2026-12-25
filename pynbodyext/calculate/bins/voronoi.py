"""Portable physical inputs to a Voronoi scene."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

from pynbody.array import SimArray
from pynbody.snapshot import SimSnap  # noqa: TC002 - public annotations

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util.camera import Camera  # noqa: TC001 - public annotations
from pynbodyext.util.voronoi import prepare_sites, scalar_column

from ._adapters.volume_image import image_type  # noqa: F401 - resolve deferred image annotations

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.volume import RenderResult, StellarLayer, TransferFunction, VoronoiVolume
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    VoronoiVolume = ForwardRef("_volume_backend().VoronoiVolume")
    RenderResult = ForwardRef("_volume_backend().RenderResult")
    StellarLayer = ForwardRef("_volume_backend().StellarLayer")
    TransferFunction = ForwardRef("_volume_backend().TransferFunction")


def _volume_backend() -> Any:
    """Resolve the numerical volume API for records, Posts and recipe replay on demand."""
    from pynbodyext.imaging import volume

    return volume


def field_names(fields: Sequence[str]) -> tuple[str, ...]:
    """Check names before expanding scalar columns into the scene constructor."""
    if not isinstance(fields, Sequence):
        raise ValueError("Supply a field name or sequence of field names.")
    names = (fields,) if isinstance(fields, str) else tuple(fields)
    if not names or any(
        not isinstance(name, str) or not name.isidentifier() or name in ("sites", "boxsize", "self", "cls")
        for name in names
    ):
        raise ValueError("Supply scalar field identifiers distinct from Voronoi geometry and constructor arguments.")
    if len(set(names)) != len(names):
        raise ValueError("Use distinct scalar field names.")
    return names


class VoronoiData(Measurement):
    """Detached generators, optional periodic lengths and scalar fields in site order.

    Geometry uses physical kpc. Periodic sites are wrapped into the given box.
    Missing scalar samples become NaN and retain their sites in the tessellation.
    Keep the result of scene() to reuse its spatial index across multiple views.

    Attributes
    ----------
    sites : SimArray
        Generator positions of shape (N, 3) in physical kpc, in field row order.
    boxsize : SimArray or None
        Periodic box lengths in kpc, or None for nonperiodic geometry.

    See Also
    --------
    VoronoiData.from_gas : Copy a gas selection with generator coordinates.
    VoronoiData.from_fields : Supply positions and named scalar columns directly.
    VolumeData : Represent scalar fields on a Cartesian grid.

    Notes
    -----
    Each named column holds one value per generator. In the piecewise constant
    model, a location uses the value at the nearest site. Projection integrates
    each value over its ray segment. Removing sites changes cell boundaries,
    so use the full relevant generator set and distinguish generator positions
    from cell centres of mass. Open cells can extend beyond the outermost sites.

    Examples
    --------
    Two sites split a 2 kpc sightline into equal lengths. Their densities
    give the warmer cell three times the weight of the cooler cell.

    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import VoronoiData
    >>> from pynbodyext.util.camera import Camera
    >>> data = VoronoiData.from_fields(
    ...     [[0, 0, -0.5], [0, 0, 0.5]], rho=SimArray([1.0, 3.0], "Msol kpc^-3"), temp=SimArray([1.0, 9.0], "K")
    ... )
    >>> camera = Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    >>> temp = data.project(camera, field="temp", statistic="mean", weight_field="rho")
    >>> assert np.isclose(temp.data[0, 0], (1 * 1 + 3 * 9) / 4)
    """

    _visual_product = "voronoi"

    sites: SimArray
    boxsize: SimArray | None

    @classmethod
    def from_fields(cls, sites: Any, *, boxsize: Any = None, **fields: Any) -> Self:
        """Copy one scalar per site.

        Bare coordinates and box lengths are in kpc.
        """
        names = field_names(tuple(fields))
        xyz, side = prepare_sites(sites, boxsize)
        data = cls(
            sites=SimArray(xyz, "kpc", copy=False), boxsize=None if side is None else SimArray(side, "kpc", copy=False)
        )
        for name in names:
            data[name] = scalar_column(fields[name], len(xyz))
        return data

    @classmethod
    def from_gas(cls, gas: SimSnap, *fields: str, boxsize: Any = None) -> Self:
        """Measure a gas selection whose positions are Voronoi generators."""
        if not len(gas) or len(gas.gas) != len(gas):
            raise ValueError("Select a nonempty gas family before measuring Voronoi fields.")
        return cls.from_fields(gas["pos"], boxsize=boxsize, **{key: gas[key] for key in field_names(fields)})

    def scene(self) -> VoronoiVolume:
        """Build a reusable scene, keeping the spatial index outside the measurement."""
        fields = {k: v for k, v in self.items() if k not in ("sites", "boxsize")}
        return _volume_backend().VoronoiVolume(self.sites, boxsize=self.boxsize, **fields)

    def project(
        self,
        camera: Camera,
        *,
        field: str = "rho",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImageData:
        """Project a scalar integral, weighted mean or finite path coverage."""
        return self.scene().project(
            camera, field=field, statistic=statistic, weight_field=weight_field, batch_size=batch_size
        )

    def render(
        self,
        camera: Camera,
        transfer: TransferFunction,
        *,
        batch_size: int = 4096,
        samples_per_cell: int = 4,
        stars: StellarLayer | None = None,
    ) -> RenderResult:
        """Integrate ordered gas and optional stellar emission through a fresh scene."""
        return self.scene().render(
            camera, transfer, batch_size=batch_size, samples_per_cell=samples_per_cell, stars=stars
        )

    def with_gradients(self, *fields: str, **options: Any) -> VoronoiVolume:
        """Return a scene with reconstructed fields using VoronoiVolume.with_gradients."""
        return self.scene().with_gradients(*fields, **options)
