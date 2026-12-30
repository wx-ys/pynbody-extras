"""Physical tracer coordinates and symmetry checks shared by orbital measurements."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from pynbodyext.analysis.orbits import phase_points
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.stellar import StellarFeatures
from pynbodyext.util.arrays import integer_ids
from pynbodyext.util.camera import alignment_basis


def basis(axis: Any) -> np.ndarray:
    """Map physical column vectors into the same right-handed chart as stellar maps."""
    pole, x, y = alignment_basis(axis)
    return np.stack((x, y, pole))


def symmetry(model: PotentialModel, pole: np.ndarray) -> str:
    """Identify supported symmetries from actual coefficients, including odd zonal terms."""
    tilted = np.hypot(*pole[:2]) > 1e-12
    spherical = True
    for part in model.components:
        if part["kind"] == "isochrone" and part["scale_radius"] == part["vertical_scale"]:
            continue
        if part["kind"] == "scf" and not part["coefficients"][:, 1:].any():
            continue
        spherical = False
        if tilted:
            return "misaligned"
        if part["kind"] == "isochrone":
            continue
        c = part["coefficients"]
        if part["kind"] == "cylindrical":
            if c[:, :, 1:].any():
                return "nonaxisymmetric"
            z = part["heights"]
            if not np.allclose(z, -z[::-1], rtol=1e-12, atol=1e-14) or not np.array_equal(c, c[:, ::-1]):
                return "asymmetric_height"
        else:
            for l in range(1, int(np.sqrt(c.shape[1]))):
                if c[:, l * l + 1 : (l + 1) ** 2].any():
                    return "nonaxisymmetric"
                if l % 2 and c[:, l * l].any():
                    return "asymmetric_height"
    return "spherical" if spherical else "axisymmetric"


def tracers(
    source: Any, position: Any, velocity: Any, axis: Any
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """Select a detached stellar measurement or explicit physical phase points."""
    ids = None
    weak = False
    if isinstance(source, StellarFeatures):
        if position is not None or velocity is not None:
            raise ValueError("StellarFeatures already includes the phase points.")
        if axis is None:
            axis = source.axis
            weak = bool(np.isnan(axis).all())
            if weak:
                axis = (0, 0, 1)
        ids = integer_ids(source.ids, "stellar ids", unique=True).copy()
        position, velocity = source.position, source.velocity
        source = source.potential
    if isinstance(source, Mapping) and set(source) in ({"components", "gravity"}, {"components", "gravity", "quality"}):
        source = PotentialModel(source)
        source._field()
    p, v = phase_points(position, velocity)
    if ids is not None and len(ids) != len(p):
        raise ValueError("Require one stellar ID per phase point.")
    return source, p, v, basis((0, 0, 1) if axis is None else axis), ids, weak


def cylindrical(p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure radius, radial speed and signed specific angular momentum in the chosen plane."""
    radius = np.hypot(p[:, 0], p[:, 1])
    vr = np.divide(np.sum(p[:, :2] * v[:, :2], axis=1), radius, out=np.full_like(radius, np.nan), where=radius > 0)
    return radius, vr, p[:, 0] * v[:, 1] - p[:, 1] * v[:, 0]
