"""Replay a gas generator measurement independently of its camera views."""

from collections.abc import Sequence
from typing import Any

from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.images import ImagePlan
from pynbodyext.calculate.bins.voronoi import VoronoiData, field_names
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.util.arrays import scalar_in_units, unit_label_for_storage
from pynbodyext.util.camera import Camera
from pynbodyext.util.voronoi import box_lengths

__all__ = ["VoronoiMeasurement"]


def _freeze_box(box: Any) -> str | float | tuple[float, ...] | None:
    """Freeze numeric lengths in kpc while retaining symbolic a and h for replay."""
    if box is None:
        return None
    if isinstance(box, str) or units.is_unit(box):
        unit = units.Unit(box) if isinstance(box, str) else box
        if scalar_in_units(unit, "kpc", "boxsize", a=1.0, h=1.0) <= 0:
            raise ValueError("Supply a positive box length.")
        return unit_label_for_storage(unit)
    side = box_lengths(box)
    return float(side) if side.ndim == 0 else tuple(map(float, side))


@PropertyBase.dataclass
class VoronoiMeasurement(PropertyBase[VoronoiData]):
    """Save scalar fields at distinct mesh generators in a nonempty gas selection.

    Parameters
    ----------
    fields : sequence of str, default ("rho",)
        Scalar gas quantities copied after physical unit conversion.
    boxsize : length or triple, optional
        Physical xyz periods in kpc, or one length for a cube.

    Returns
    -------
    VoronoiData
        .run(sim).value holds sites of shape (N, 3) in kpc, a periodic boxsize or
        None and detached fields of length N.

    See Also
    --------
    LeafGrid : Deposit particle masses on an adaptive Cartesian hierarchy.

    Notes
    -----
    Supply all gas sites affecting the view. A filter changes the tessellation.
    The active positions must be mesh generators. Provide a positive boxsize
    or xyz lengths to repeat the volume. Bare lengths are in physical kpc.
    Snapshot metadata never enables periodicity implicitly. Missing samples
    retain their sites and reduce the finite path coverage.

    Each nearest-site cell inherits its generator value. The spatial index is
    deferred until a spatial query.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import VoronoiMeasurement
    >>> mesh = VoronoiMeasurement(("rho",))(gas)
    >>> np.testing.assert_allclose(mesh.sites[:, 0], [0.5, 1.5])
    >>> assert mesh.boxsize is None
    """

    signature_name = "pynbodyext.properties.VoronoiMeasurement"

    @staticmethod
    def _source_method(init: dict[str, Any]) -> str:
        return "voronoi"

    fields: Sequence[str] = ("rho",)
    boxsize: Any = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self.fields = field_names(self.fields)
        self.boxsize = _freeze_box(self.boxsize)
        record_init_value(self, "fields", self.fields)
        record_init_value(self, "boxsize", self.boxsize)

    def calculate(self, sim: SimSnap, params: Any = None) -> VoronoiData:
        """Package gas generator positions and selected scalar fields for Voronoi sampling."""
        return VoronoiData.from_gas(sim, *params.fields, boxsize=params.boxsize)

    def project(
        self,
        camera: Camera,
        *,
        field: str = "rho",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImagePlan:
        """Bind a camera projection to this measurement for further image processing."""
        from pynbodyext.calculate.bins.volumes import VoronoiProjection

        return VoronoiProjection(camera, field, statistic, weight_field, batch_size)(self)
