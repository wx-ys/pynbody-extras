"""Trusted constructors for visual values stored separately from calculator recipes."""

from typing import Any

import numpy as np

from pynbodyext.calculate.interfaces import _register_builtin_factory
from pynbodyext.util.camera import Camera


def _image(data: dict[str, Any]) -> Any:
    from pynbodyext.imaging.image import ImageData, ImageOp

    ops = tuple(ImageOp(name, params) for name, params in data["ops"])
    return ImageData(**{**data, "ops": ops})


def _isophotes(data: dict[str, Any]) -> Any:
    from pynbodyext.imaging.image import Isophote, IsophoteList

    if type(data["single"]) is not bool:
        raise ValueError("Expected a single ring or an isophote profile.")
    cls = Isophote if data["single"] else IsophoteList
    columns = dict(data["columns"])
    if "int_err_fit" not in columns:
        # Earlier profiles saved the conditional mean error only.
        columns["int_err_fit"] = columns["int_err"] * np.nan
    return cls(
        **columns,
        _samples=data["samples"],
        _y_scale=data["scale"],
        method=data.get("method", "classic"),
        sampling=data.get("sampling", "polar"),
    )


def _kinemetry(data: dict[str, Any]) -> Any:
    from pynbodyext.imaging.image import KinemetryProfile, KinemetryRing

    if type(data["single"]) is not bool:
        raise ValueError("Expected a single ring or a kinemetry profile.")
    cls = KinemetryRing if data["single"] else KinemetryProfile
    return cls(**data["columns"], _y_scale=data["scale"])


def _photometric_fit(data: dict[str, Any]) -> Any:
    from pynbodyext.imaging.photometry import PhotometricFit

    return PhotometricFit.from_dict(data)


def _view(data: dict[str, Any]) -> Any:
    from .observations import View

    return View.from_dict(data)


def _volume_backend() -> Any:
    from pynbodyext.imaging import volume

    return volume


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


_register_builtin_factory("image_v1", _image)
_register_builtin_factory("isophotes_v1", _isophotes)
_register_builtin_factory("kinemetry_v1", _kinemetry)
_register_builtin_factory("photometric_fit_v1", _photometric_fit)
_register_builtin_factory("camera_v1", Camera.from_dict)
_register_builtin_factory("view_v1", _view)
_register_builtin_factory("transfer_v1", lambda data: _volume_backend().TransferFunction.from_dict(data))
_register_builtin_factory("camera_path_v1", lambda data: _volume_backend().CameraPath(**data))
_register_builtin_factory("render_frame_v1", lambda data: _frame(data, evolving=False))
_register_builtin_factory("evolution_frame_v1", lambda data: _frame(data, evolving=True))


def _restore_multiband(pairs: tuple[tuple[str, Any], ...]) -> Any:
    # Store ordered pairs because the portable dict codec sorts keys.
    bands = dict(pairs)
    if len(bands) != len(pairs):
        raise ValueError("Cannot restore duplicate band names.")
    return _volume_backend().MultibandImage(bands)


_register_builtin_factory("multiband_v1", _restore_multiband)
