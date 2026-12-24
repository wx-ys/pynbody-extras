"""Use portable camera and display records for interaction and playback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np

from pynbodyext.calculate import View
from pynbodyext.imaging.volume import Camera, CameraPath
from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.plot.image import get_cmap
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.viz.colors import _norm


def _object(data: Any, keys: str) -> dict[str, Any]:
    if not isinstance(data, dict) or data.keys() != set(keys.split()):
        raise ValueError(f"Expected an object with fields {keys}.")
    return data


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a nonempty name.")
    return value


def fields(view: View) -> tuple[str, ...]:
    return tuple(dict.fromkeys([*(p[0] for p in view.projections), *(view.bands if view.transfer else ())]))


@dataclass(frozen=True, eq=False)
class DisplayState:
    """A camera request and independently validated display settings."""

    view: View
    field: str
    cmap: str = "viridis"
    scale: str = "linear"
    limits: tuple[float, float] | None = None
    shade: bool = False
    white: float | None = None

    def __post_init__(self) -> None:
        if _name(self.field) not in fields(self.view):
            raise ValueError("Choose a requested field or render band.")
        get_cmap(_name(self.cmap))
        if (
            type(self.shade) is not bool
            or self.shade
            and (
                self.view.camera.projection != "orthographic"
                or not any(name == self.field and mode == "peak_depth" for name, mode, *_ in self.view.projections)
            )
        ):
            raise ValueError("Choose an orthographic peak_depth map for shading.")
        if self.white is not None:
            if self.shade or self.view.transfer is None:
                raise ValueError("RGB display requires a render and no surface shading.")
            object.__setattr__(self, "white", _number(self.white, "white"))
        if self.scale not in ("linear", "symmetric", "log"):
            raise ValueError("Choose a linear, symmetric or log scale.")
        if self.limits is not None:
            raw = np.asarray(self.limits)
            if raw.shape != (2,) or raw.dtype.kind not in "iuf":
                raise ValueError("Choose two finite colour limits.")
            limits = (float(raw[0]), float(raw[1]))
            _norm(self.scale, limits)
            object.__setattr__(self, "limits", limits)

    def describe(self) -> dict[str, Any]:
        return {
            "view": self.view.to_dict(),
            "field": self.field,
            "cmap": self.cmap,
            "scale": self.scale,
            "limits": self.limits,
            "shade": self.shade,
            "white": self.white,
        }

    @classmethod
    def parse(cls, data: Any) -> Self:
        d = _object(data, "view field cmap scale limits shade white")
        return cls(**{**d, "view": View.from_dict(d["view"])})


@dataclass(frozen=True)
class Bookmark:
    state: DisplayState
    particle_ids: tuple[int, ...]
    pixel: tuple[int, int] | None

    @classmethod
    def create(cls, state: DisplayState, particle_ids: Any, pixel: Any) -> Self:
        ids = tuple(as_integer(x, "particle ID", 0) for x in particle_ids)
        if pixel is not None:
            if len(pixel) != 2 or any(
                as_integer(i, "pixel", 0) >= n for i, n in zip(pixel, state.view.camera.resolution, strict=True)
            ):
                raise ValueError("Choose a valid detector pixel.")
            pixel = (int(pixel[0]), int(pixel[1]))
            if state.view.camera.projection == "fisheye" and not state.view.camera.valid_pixels[pixel]:
                raise ValueError("Pixel is outside the fisheye aperture.")
        return cls(state, ids, pixel)

    def describe(self) -> dict[str, Any]:
        return {"state": self.state.describe(), "particle_ids": self.particle_ids, "pixel": self.pixel}


class Recording:
    """Keep monotonic interaction seconds separate from physical snapshot times."""

    def __init__(self) -> None:
        self.start: float | None = None
        self.events: list[tuple[float, DisplayState]] = []
        self.bookmarks: dict[str, Bookmark] = {}

    def record(self, state: DisplayState) -> None:
        self.events = [(0.0, state)]
        self.start = time.perf_counter()

    def capture(self, state: DisplayState) -> None:
        if self.start is None:
            return
        elapsed = time.perf_counter() - self.start
        if elapsed <= self.events[-1][0]:
            self.events[-1] = (self.events[-1][0], state)
        else:
            self.events.append((elapsed, state))

    def path(self, frames: int | None, easing: str) -> CameraPath:
        if not self.events:
            raise ValueError("Record at least one camera pose first.")
        # Only relative time intervals enter CameraPath interpolation.
        return CameraPath.keyframes(((t, s.view.camera) for t, s in self.events), frames=frames, easing=easing)

    def dump(
        self,
        current: DisplayState,
        ref: Any,
        path: str | Path | None,
        *,
        home: Camera,
        focus_field: str,
        preview_size: int,
        fps: float,
    ) -> dict[str, Any]:
        data = {
            "version": 1,
            "source": ref.as_dict() if ref is not None else None,
            "home": home.to_dict(),
            "controls": {"focus_field": focus_field, "preview_size": preview_size, "fps": fps},
            "current": current.describe(),
            "events": [{"seconds": t, "state": s.describe()} for t, s in self.events],
            "bookmarks": {name: b.describe() for name, b in self.bookmarks.items()},
        }
        encoded = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
        if path is not None:
            Path(path).write_text(encoded, encoding="utf-8")
        return json.loads(encoded)

    @classmethod
    def read(cls, recipe: dict[str, Any] | str | Path) -> tuple[Self, DisplayState, Any, Camera, dict[str, Any]]:
        data = json.loads(Path(recipe).read_text(encoding="utf-8")) if isinstance(recipe, (str, Path)) else recipe
        d = _object(data, "version source current bookmarks events home controls")
        if (
            type(d["version"]) is not int
            or d["version"] != 1
            or not isinstance(d["bookmarks"], dict)
            or not isinstance(d["events"], list)
        ):
            raise ValueError("Expected a version 1 exploration recipe.")
        current = DisplayState.parse(d["current"])
        home = Camera.from_dict(d["home"])
        if home.resolution != current.view.camera.resolution or home.projection != current.view.camera.projection:
            raise ValueError("The home camera must use the original detector.")
        controls = _object(d["controls"], "focus_field preview_size fps")
        _name(controls["focus_field"])
        as_integer(controls["preview_size"], "preview_size")
        _number(controls["fps"], "fps")
        result = cls()

        def checked(raw: Any) -> DisplayState:
            state = DisplayState.parse(raw)
            first = current.view.camera
            cam = state.view.camera
            if (
                cam.projection != first.projection
                or cam.resolution != first.resolution
                or replace(state.view, camera=first).to_dict() != current.view.to_dict()
            ):
                raise ValueError("All states must share the observation definition and detector.")
            return state

        for key, value in d["bookmarks"].items():
            b = _object(value, "state particle_ids pixel")
            result.bookmarks[_name(key)] = Bookmark.create(checked(b["state"]), b["particle_ids"], b["pixel"])
        for value in d["events"]:
            event = _object(value, "seconds state")
            t = scalar_in_units(event["seconds"], "s", "seconds")
            if (result.events and t <= result.events[-1][0]) or (not result.events and t != 0.0):
                raise ValueError("Recorded seconds start at zero and increase strictly.")
            result.events.append((t, checked(event["state"])))
        return result, current, d["source"], home, controls
