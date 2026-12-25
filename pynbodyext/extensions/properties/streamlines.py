"""Arc-length integration of static vector fields in physical coordinates."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.extensions._shared.parameters import _freeze, _freeze_line
from pynbodyext.kernels.streamlines import _integrate, _sph_probe
from pynbodyext.util._particle_fields import _read
from pynbodyext.util._sph_inputs import particle_supports
from pynbodyext.util.arrays import scalar_in_units as _scalar

__all__ = ["SPHStreamline"]


@PropertyBase.dataclass
class SPHStreamline(PropertyBase[dict[str, Any]]):
    """Trace a static gas field with one reusable source index.

    Parameters
    ----------
    seed : array-like
        Starting physical xyz position in kpc.
    step : length
        Positive arc step in kpc.
    length : length
        Maximum path length in kpc per direction.
    field : str, default "vel"
        Particle vector determining the local tangent.
    fields : sequence of str, optional
        Additional scalar quantities sampled along the line.
    direction : {"forward", "backward", "both"}
        Integrate along the field, against it or in both directions (default).
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    box_size : length, optional
        Cubic period in kpc.

    Returns
    -------
    dict
        .run(sim).value contains positions and signed arc lengths in kpc, vector
        coverage, sampled fields and termination status for each branch.

    See Also
    --------
    SPHSample : Check interpolation and support at selected points.

    Notes
    -----
    Use physical xyz seed, step, length per direction, and optional cubic
    box_size (bare kpc). Field values follow normalized SPHSample volume
    weights. coverage is their dimensionless pre-normalization sum.
    Direction and outputs follow streamline.

    Use the kernel-interpolated unit tangent for arc-length steps. A branch can
    end before reaching the requested length if it runs out of kernel support.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc. Use h
    = 0.4 kpc, density 1 Msol/kpc³ and velocity -10 km/s along z at the first
    point.

    >>> import numpy as np
    >>> from pynbodyext.properties import SPHStreamline
    >>> trace = SPHStreamline([0.5] * 3, 0.1, 0.2, direction="forward")
    >>> np.testing.assert_allclose(trace(gas)["position"][-1], [0.5, 0.5, 0.3])
    """

    signature_name = "pynbodyext.properties.SPHStreamline"
    seed: Any
    step: Any
    length: Any
    field: str = "vel"
    fields: Sequence[str] = ()
    direction: str = "both"
    smooth_field: str = "smooth"
    box_size: Any = None

    def __post_init__(self) -> None:
        _freeze_line(self)
        if self.box_size is not None:
            _freeze(self, box_size=_scalar(self.box_size, "kpc", "box_size"))
            if self.box_size <= 0:
                raise ValueError("box_size must be positive.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Integrate a streamline through an SPH vector field and sample optional scalars along its path."""
        names = (params.field, *params.fields)
        if len(set(names)) != len(names):
            raise ValueError("Use distinct fields.")
        data = []
        physical = []
        for i, name in enumerate(names):
            values, unit = _read(sim, name, None)
            if values.shape != ((len(sim), 3) if not i else (len(sim),)):
                raise ValueError("Supply one vector and optional scalar fields.")
            if i and name in ("temp", "rho") and np.any(values < 0):
                raise ValueError(f"{name} must be nonnegative.")
            data.append(values)
            physical.append(unit)
        probe = _sph_probe(particle_supports(sim, params.smooth_field), np.column_stack(data), params.box_size)
        period = None if params.box_size is None else np.full(3, params.box_size)
        result, extras = _integrate(
            probe, params.seed, params.step, params.length, params.direction, physical[0], period
        )
        result["fields"] = {name: SimArray(extras[:, i], physical[i + 1]) for i, name in enumerate(params.fields)}
        return result
