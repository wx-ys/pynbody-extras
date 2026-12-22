"""Detached Cartesian scalar fields for scientific projections and ordered rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.calculate.nodes.post import Post
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util.arrays import grid_context, increasing_edges, physical_unit
from pynbodyext.util.camera import Camera  # noqa: TC001 - public annotations

from ._gas_maps import _edges_kpc
from ._values import _array, _unit
from .arrays import Field3D
from .images import ProjectionImage, image_type  # noqa: F401 - resolve deferred image annotations

if TYPE_CHECKING:
    from pynbodyext.plot.image import ImageData
    from pynbodyext.plot.volume import RenderResult, StellarLayer, TransferFunction
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    RenderResult = ForwardRef("_volume_plot().RenderResult")
    StellarLayer = ForwardRef("_volume_plot().StellarLayer")
    TransferFunction = ForwardRef("_volume_plot().TransferFunction")


def _volume_plot() -> Any:
    from pynbodyext.plot import volume

    return volume


class VolumeData(Measurement):
    """A particle-free grid in bin order with kpc edges and physical scalar fields.

    The selected field is stored under the key "values". Use from_fields
    to choose all column names. A mass sum remains a mass sum. For a
    column density, project a density field instead.
    """

    axes: tuple[str, ...]
    edges: tuple[SimArray, ...]
    include_rightmost: tuple[bool, ...]
    periodic: bool

    @classmethod
    def from_fields(cls, *, periodic: bool = False, **fields: Field3D) -> VolumeData:
        """Copy named fields on a common grid. Set periodic to repeat this box when tracing."""
        if not isinstance(periodic, bool):
            raise TypeError("periodic must be a Boolean.")
        if not fields:
            raise ValueError("Supply at least one named field.")
        volume = cls(periodic=periodic)
        for name, field in fields.items():
            volume._add(name, field)
        return volume

    def _add(self, name: str, field: Field3D) -> None:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name in self
            or name in ("axes", "edges", "include_rightmost", "periodic")
        ):
            raise ValueError("Use a distinct field identifier that does not replace grid geometry.")
        if not isinstance(field, Field3D):
            raise TypeError("A volume requires a Field3D for each scalar column.")
        grid = field._require_grid("volume")
        axes = tuple(axis.prop for axis in grid.axes)
        if len(axes) != 3 or not all(isinstance(a, str) for a in axes) or set(axes) != set("xyz"):
            raise ValueError("A volume requires three distinct Cartesian axes x, y and z.")
        edges = tuple(SimArray(increasing_edges(_edges_kpc(None, grid, i), "edges"), "kpc") for i in range(3))
        flags = tuple(axis.include_rightmost for axis in grid.axes)
        if "axes" not in self:
            self.update(axes=axes, edges=edges, include_rightmost=flags)
        elif (
            axes != self.axes
            or flags != self.include_rightmost
            or any(not np.array_equal(a, b) for a, b in zip(edges, self.edges, strict=True))
        ):
            raise ValueError("Volume fields must align in axis order, physical edges and boundary flags.")
        source = _unit(field)
        target = physical_unit(source)
        scale = source.ratio(target, **grid_context(grid))
        raw = _array(field)
        data = raw.copy() if scale == 1 else np.multiply(raw, scale, dtype=float)
        self[name] = SimArray(data, target, copy=False)

    def with_field(self, name: str, field: Field3D) -> VolumeData:
        """Return a new mapping sharing existing columns, with a detached copy of field."""
        result = VolumeData(self)
        result._add(name, field)
        return result

    def project(
        self, camera: Camera, *, field: str = "values", weight_field: str | None = None, statistic: str = "integral"
    ) -> ImageData:
        """Project one scalar statistic. Weights affect moments, leaving the integral unchanged."""
        from pynbodyext.util.rays import project_grid

        maps = project_grid(self, camera, field=field, weight_field=weight_field)
        return ProjectionImage(statistic).apply(maps)

    def render(
        self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096, stars: StellarLayer | None = None
    ) -> RenderResult:
        """Render gas and optional stellar point sources with the shared scientific camera."""
        return _volume_plot().render(self, camera, transfer, batch_size=batch_size, stars=stars)


register_node_factory("volume_type", lambda: VolumeData)


@dataclass(frozen=True)
class AsVolume(Post[Field3D, VolumeData], name="as_volume"):
    """Expose a measured Cartesian field as a replayable volume."""

    def process(self, value: Field3D) -> VolumeData:
        return value.volume
