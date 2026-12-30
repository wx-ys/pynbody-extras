"""Portable static detector settings shared by the image and named-band Posts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util._integers import check_integer

if TYPE_CHECKING:
    from pynbodyext.imaging.photometry import PhotometricFit

_FIELDS = ("psf", "mask", "variance", "covariance", "noise_power", "background", "aperture")
_TAG = "photometry_field_v1"


def _field(value: Any, *, restore: bool) -> Any:
    from pynbody import units

    from pynbodyext.calculate.store.codec import ValueCodec
    from pynbodyext.util.arrays import unit_label_for_storage

    # Arrays longer than the normal signature inline limit would lose replay.
    # Keep static response maps via the existing portable value codec.
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str) and value[0] == _TAG:
        return ValueCodec(portable_only=True).decode(value[1]) if restore else value
    if isinstance(value, dict):
        return {k: _field(v, restore=restore) for k, v in value.items()}
    if restore or value is None or type(value) in (float, int, bool):
        return value
    if units.is_unit(value):
        return unit_label_for_storage(value)
    if getattr(value, "bins", None) is not None:
        from pynbodyext.imaging.image import as_image

        value = as_image(value)
    if isinstance(value, (tuple, list)):
        value = np.asarray(value)
    return _TAG, ValueCodec(portable_only=True).encode(value)


@dataclass(frozen=True)
class PhotometrySettings:
    """Keep the two Post configurations identical and safe to reconstruct."""

    model: str | dict[str, Any] = "sersic"
    _: KW_ONLY
    kind: str = "auto"
    objective: str = "auto"
    surface_brightness: bool | None = None
    psf: Any = None
    psf_oversample: int | dict[str, int] = 1
    mask: Any = None
    variance: Any = None
    covariance: Any = field(default=None, metadata={"post_omit_default": True})
    noise_power: Any = field(default=None, metadata={"post_omit_default": True})
    background: Any = 0.0
    aperture: Any = None
    softening: Any = None
    sky: bool | str = False
    shared_center: bool | None = None
    fixed: dict[str, Any] | None = None
    bounds: dict[str, tuple[Any, Any]] | None = None
    ties: dict[str, str] | None = None
    order: int = 2
    starts: int = 1
    seed: int = 0
    max_nfev: int = 150
    backend: str = "auto"

    def __post_init__(self) -> None:
        for name in ("starts", "order", "max_nfev"):
            check_integer(getattr(self, name), name)
        check_integer(self.seed, "seed", 0)
        if isinstance(self.psf_oversample, dict):
            for ratio in self.psf_oversample.values():
                check_integer(ratio, "psf_oversample")
        else:
            check_integer(self.psf_oversample, "psf_oversample")
        if not isinstance(self.objective, str) or not isinstance(self.backend, str):
            raise TypeError("Use named objectives and backends in a replayable photometry Post.")
        for key in ("model", "fixed", "bounds", "ties", "softening", "psf_oversample"):
            object.__setattr__(self, key, deepcopy(getattr(self, key)))
        for key in _FIELDS:
            object.__setattr__(self, key, _field(getattr(self, key), restore=False))

    def _arguments(self, *, restore: bool) -> dict[str, Any]:
        settings = {f.name: getattr(self, f.name) for f in fields(PhotometrySettings)}
        if restore:
            for key in _FIELDS:
                settings[key] = _field(settings[key], restore=True)
        return settings

    def _measure(self, value: Any) -> PhotometricFit:
        from pynbodyext.imaging.photometry import fit

        return fit(value, **self._arguments(restore=True))
