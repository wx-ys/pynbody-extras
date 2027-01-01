"""Rotate a snapshot or selection to align a measured vector with the z-axis."""

from dataclasses import field

import numpy as np
from pynbody.transformation import Rotation

from pynbodyext.calculate import Param, TransformBase
from pynbodyext.util.arrays import required_array
from pynbodyext.util.camera import alignment_basis
from pynbodyext.util.rotation import FieldRotation

from ._native import _NativeTransform

__all__ = ["AlignVec"]

_SPATIAL = frozenset({"pos", "vel", "acc", "B", "Acceleration", "MagneticField", "CenterOfMass"})


@TransformBase.dataclass
class AlignVec(_NativeTransform[Rotation]):
    """Rotate the selected frame to align a nonzero vector with positive z.

    Parameters
    ----------
    vector : array-like or Callable
        The vector to align with the z-axis. Can be a Param that depends on the simulation
    up : array-like, optional
        for y-axis alignment. If None, a safe default is chosen to avoid parallelism with the vector.
    extra_vectors : tuple of str, optional
        Additional spatial vector fields to rotate. By default rotate pos, vel,
        acc, B, Acceleration, MagneticField and CenterOfMass when present.
        Other three-column arrays keep their original components.
    move_all : bool, default: True
        Whether to move all particles or only a subset.

    Returns
    -------
    Transformation
        A reversible handle for a direct call. Use handle.revert() when finished.

    See Also
    --------
    pynbodyext.calculate.Pipeline : Share the frame across outputs and restore it on exit.

    Notes
    -----
    The orthonormal rotation maps vector/|vector| to the z unit vector.
    A parallel or numerically indistinguishable up vector (sine of the
    separation below 1e-12) leaves the in-plane reference undefined.
    With move_all=True the transformation affects the ancestor snapshot.
    With move_all=False it acts on the current view.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0., 1., 3.]
    >>> sim["mass"][:] = [1., 2., 3.]
    >>> sim["vel"].units = "km s^-1"
    >>> from pynbodyext.transforms import AlignVec
    >>> handle = AlignVec([1., 0., 0.])(sim)
    >>> assert abs(float(sim['pos'][1, 2]) - 1.) < 1e-10
    >>> handle.revert()
    >>> assert float(sim["pos"][-1, 0]) == 3.
    """

    signature_name = "pynbodyext.transforms.AlignVec"
    signature_version = 1
    frame_operation = "rotation"

    vector: Param[np.ndarray]
    up: np.ndarray | None = None
    extra_vectors: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.extra_vectors, tuple) or any(
            not isinstance(name, str) or not name for name in self.extra_vectors
        ):
            raise ValueError("extra_vectors must be a tuple of nonempty field names.")

    def _rotation_names(self) -> frozenset[str]:
        return _SPATIAL.union(self.extra_vectors)

    def prepare_params(self, sim, values):
        # Reject undefined axes while the caller's frame is still known.
        """Validate the alignment direction and reject a parallel up vector before preparing the rotation."""
        direction = self._unit_direction(values["vector"])
        if self.up is not None:
            up = self._unit_direction(self.up)
            if np.linalg.norm(np.cross(up, direction)) < 1e-12:
                raise ValueError("The up vector is parallel to the alignment direction")
        return super().prepare_params(sim, values)

    @staticmethod
    def _unit_direction(vector: np.ndarray) -> np.ndarray:
        ang = np.asarray(required_array(vector, "Alignment vector"), dtype=float)
        if ang.shape != (3,) or np.isinf(ang).any():
            raise ValueError("Alignment requires a finite three-component direction")
        scale = np.max(np.abs(ang))
        if np.isnan(ang).any() or scale == 0:
            raise ValueError(f"Angular momentum vector is zero or NaN {ang}")
        scaled = ang / scale
        return scaled / np.linalg.norm(scaled)

    def build_handle(self, sim, target, params=None):
        """Apply the transform and return a handle."""
        normal, x, y = alignment_basis(params.vector, params.up)
        return FieldRotation(target, np.stack((x, y, normal)), self._rotation_names(), self.__class__.__name__)
