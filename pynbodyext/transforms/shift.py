"""Translate positions or velocities into a specified or measured rest frame."""

from typing import Any, cast

import numpy as np
from pynbody.array import SimArray
from pynbody.transformation import GenericTranslation

from pynbodyext.calculate import Param, TransformBase
from pynbodyext.util._type import SimNpArray

__all__ = ["ShiftPosTo", "ShiftVelTo"]


@TransformBase.dataclass
class ShiftPosTo(TransformBase[GenericTranslation]):
    """Translate positions into a chosen spatial frame.

    Parameters
    ----------
    mode : str, callable, or ndarray, default: "ssc"
        Method to determine the center. Options are:
        - "ssc": Shrinking sphere center
        - "com": Center of mass
        - "pot": Potential minimum
        - "hyb": Hybrid method (initially "pot" or "com", then "ssc")
        - callable: A function that returns the center
        - array-like: Directly specify the center coordinates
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
    Subtract the resolved centre from each selected position. For a
    centre of mass use sum(m_i x_i)/sum(m_i) after resolving any box seam.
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
    >>> from pynbodyext.transforms import ShiftPosTo
    >>> import numpy as np
    >>> handle = ShiftPosTo(np.array([1., 0., 0.]))(sim)
    >>> assert float(sim['pos'][0, 0]) == -1.
    >>> handle.revert()
    >>> assert float(sim["pos"][-1, 0]) == 3.
    """

    signature_name = "pynbodyext.transforms.ShiftPosTo"
    frame_operation = "shift_pos"

    mode: Param[SimNpArray | str] = Param(default="ssc", field_name="pos")

    def __post_init__(self) -> None:
        self.description = "given"
        mode = self.mode
        if isinstance(mode, str):
            if mode not in ("ssc", "com", "pot", "hyb"):
                raise ValueError(f"Invalid mode: {mode}. Expected one of ['ssc', 'com', 'pot', 'hyb'].")
            self.description = mode
            from pynbodyext.properties import CenPos

            mode = CenPos(mode)  # type: ignore
        elif not (callable(mode) or isinstance(mode, (np.ndarray, SimArray))):
            raise ValueError(f"Invalid mode type: {type(mode)}. Expected str, callable, or array.")
        self.mode = mode

    def build_handle(self, sim, target, params=None):
        """Subtract the resolved centre from target positions and return a reversible translation."""
        cen = params.mode
        return GenericTranslation(target, "pos", -cen, description=f"PosToCenter_{self.description}")


@TransformBase.dataclass
class ShiftVelTo(TransformBase[GenericTranslation]):
    """Subtract a reference velocity from the active particle velocities.

    Parameters
    ----------
    mode : str, callable, or ndarray, default: "com"
        Method to determine the velocity center. Options are:
        - "com": Center of mass velocity
        - callable: A function that returns the velocity center
        - array-like: Directly specify the velocity center coordinates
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
    For a mass-weighted rest frame the offset is sum(m_i v_i)/sum(m_i).
    Resolve the reference on the intended tracer population before computing
    angular momentum or radial velocities.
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
    >>> from pynbodyext.transforms import ShiftVelTo
    >>> import numpy as np
    >>> handle = ShiftVelTo(np.array([1., 0., 0.]))(sim)
    >>> assert float(sim['vel'][0, 0]) == -1.
    >>> handle.revert()
    >>> assert float(sim["pos"][-1, 0]) == 3.
    """

    signature_name = "pynbodyext.transforms.ShiftVelTo"
    frame_operation = "shift_vel"

    mode: Param[SimNpArray | str] = Param(default="com", field_name="vel")

    def __post_init__(self) -> None:
        self.description = "given"
        mode = self.mode
        if isinstance(mode, str):
            if mode != "com":
                raise ValueError(f"Invalid mode: {mode}. Expected 'com'.")
            self.description = mode
            from pynbodyext.properties import CenVel

            mode = cast("Any", CenVel)(mode)
        elif not (callable(mode) or isinstance(mode, (np.ndarray, SimArray))):
            raise ValueError(f"Invalid mode type: {type(mode)}. Expected str, callable, or array.")
        self.mode = mode

    def build_handle(self, sim, target, params=None):
        """Subtract the resolved bulk velocity from target velocities and return a reversible translation."""
        vcen = params.mode
        return GenericTranslation(target, "vel", -vcen, description=f"VelToCenter_{self.description}")
