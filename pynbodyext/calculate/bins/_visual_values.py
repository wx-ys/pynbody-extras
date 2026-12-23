"""Trusted constructors for visual values stored separately from calculator recipes."""

from typing import Any

import numpy as np

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.util.camera import Camera

from .observations import View
from .voronoi import _volume_backend


def _frame(data: dict[str, Any], *, evolving: bool) -> Any:
    camera = data["camera"]
    if not isinstance(camera, Camera):
        raise ValueError("A stored render requires a camera.")
    shape = camera.resolution[::-1]
    for name in ("rgb", "coverage", "transmittance"):
        values = data[name]
        expected = (*shape, 3) if name == "rgb" else shape
        if not isinstance(values, np.ndarray) or values.shape != expected or values.dtype.kind not in "fiu":
            raise ValueError(f"Stored {name} must match the camera resolution.")
    cls = _volume_backend().EvolutionFrame if evolving else _volume_backend().RenderResult
    return cls(**data)


register_node_factory("camera_v1", Camera.from_dict)
register_node_factory("view_v1", View.from_dict)
register_node_factory("transfer_v1", lambda data: _volume_backend().TransferFunction.from_dict(data))
register_node_factory("camera_path_v1", lambda data: _volume_backend().CameraPath(**data))
register_node_factory("render_frame_v1", lambda data: _frame(data, evolving=False))
register_node_factory("evolution_frame_v1", lambda data: _frame(data, evolving=True))
