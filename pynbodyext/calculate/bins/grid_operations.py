"""Operations shared by measured grids and their particle-free archives."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, cast

from numpy.typing import ArrayLike  # noqa: TC002 - public annotations

from pynbodyext._assembly import resolve_post as _resolve_post

from .arrays import Field2D, _FieldT

if TYPE_CHECKING:
    from .kinematics import KinematicsResult
else:
    from typing import ForwardRef

    from ._adapters.fields import kinematics_type  # noqa: F401 - deferred public annotation

    KinematicsResult = ForwardRef("kinematics_type()")


class GridOperations(Generic[_FieldT]):
    """Numerical operations over selected, aligned grid columns."""

    if TYPE_CHECKING:

        def select(self, *keys: Any) -> Any: ...

    def conditional(
        self,
        axis: int | str,
        *,
        field: str = "mass.sum",
        threshold: Any = None,
        per_dex: bool = False,
        numerator: str | None = None,
    ) -> dict[str, Any]:
        """Compute a conditional distribution from sums on this grid."""
        op = _resolve_post("value.conditional")(axis, field, threshold, per_dex, numerator)
        return op.apply(self.select(*op.requires))

    def kinematics(
        self: GridOperations[Field2D],
        *,
        weight_field: str = "mass",
        band: str | None = None,
        systemic_velocity: float | str = 0.0,
        apertures: Any = (),
        axis_ratio: float = 1.0,
        pa_deg: float = 0.0,
        psf: ArrayLike | None = None,
        bin_num: ArrayLike | None = None,
    ) -> KinematicsResult:
        """Measure the LOS velocity distribution, then optionally mix pixels and sum apertures."""
        from .kinematics import projected_kinematics

        result = projected_kinematics(
            self,
            weight_field=weight_field,
            band=band,
            systemic_velocity=systemic_velocity,
            apertures=apertures,
            axis_ratio=axis_ratio,
            pa_deg=pa_deg,
            psf=psf,
            bin_num=bin_num,
        )
        return cast("KinematicsResult", result)
