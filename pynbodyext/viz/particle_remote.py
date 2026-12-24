"""Exchange a camera description and RGB bytes on an existing binary connection."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable  # noqa: TC003 - public annotations
from threading import Lock
from typing import Any, BinaryIO

import numpy as np

from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.util.camera import Camera

from .effects import _Backend, _use_gpu
from .particle_scene import ParticleScene, _Cuts, _ranges

_MAX_HEADER = 16384


def _header(data: dict[str, Any]) -> bytes:
    line = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"
    if len(line) > _MAX_HEADER:
        raise ValueError("Particle preview header exceeds 16 KiB.")
    return line


def _read(reader: BinaryIO) -> dict[str, Any] | None:
    line = reader.readline(_MAX_HEADER + 1)
    if not line:
        return None
    if len(line) > _MAX_HEADER or not line.endswith(b"\n"):
        raise ValueError("Incomplete or excessive particle preview header.")
    data = json.loads(line)
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected a version 1 particle preview header.")
    return data


def _request(
    scene: ParticleScene, request: dict[str, Any], allowed: frozenset[str], backend: _Backend, max_side: int
) -> bytes:
    if set(request) != {"version", "camera", "options"}:
        raise ValueError("Invalid preview request.")
    options = request["options"]
    if not isinstance(options, dict) or options.keys() - {"exposure", "min_radius_px", "cuts", "multiresolution"}:
        raise ValueError("Unknown preview options.")
    if _ranges(options.get("cuts")).keys() - allowed:
        raise ValueError("Requested filter is unavailable.")
    description = request["camera"]
    if not isinstance(description, dict) or description.get("projection") != "orthographic":
        raise ValueError("Choose an orthographic camera.")
    size = description.get("resolution")
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or not 0 < n <= max_side for n in size):
        raise ValueError("Preview resolution outside the allowed range.")
    camera = Camera.from_dict(description)
    try:
        rgb = scene.preview(camera, backend=backend, **options)
    except Exception as exc:
        raise RuntimeError("Worker rendering failed.") from exc
    return np.rint(rgb * 255).astype(np.uint8).tobytes()


def serve_particles(
    scene: ParticleScene,
    *,
    reader: BinaryIO | None = None,
    writer: BinaryIO | None = None,
    filters: Iterable[str] = (),
    backend: _Backend = "numpy",
    max_side: int = 2048,
) -> None:
    """Render a preconfigured particle scene for a client on a trusted binary stream.

    Parameters
    ----------
    scene : ParticleScene
        Populations and colour scales defined on the worker.
    reader, writer : binary streams, optional
        Buffered input and output. Default to standard input and output.
    filters : iterable of str
        Only these scalar fields may be filtered. None are enabled by default.
    backend : {'numpy', 'auto', 'gpu'}
        Device policy on the worker.
    max_side : int
        Maximum accepted pixel count on either axis, default 2048.

    Returns
    -------
    None
        Process requests sequentially until end of input. Leave streams open.

    See Also
    --------
    RemoteParticles : Request preview pixels from the local side.

    Notes
    -----
    Use a private connection such as the pipes of an SSH process without a
    terminal. Reserve stdout for this protocol. No socket is opened here.
    Each response carries a short JSON header and optionally raw RGB8 pixels.
    Transport authentication and worker lifetime belong to the caller.

    Examples
    --------
    >>> import io
    >>> from pynbodyext import viz
    >>> s = viz.particles({"pos": [[0, 0, 0]], "mass": [1]})
    >>> viz.serve_particles(s, reader=io.BytesIO(), writer=io.BytesIO())
    """
    if not isinstance(scene, ParticleScene):
        raise TypeError("Choose a ParticleScene to serve.")
    if type(max_side) is not int or max_side < 1:
        raise ValueError("Choose a positive integer max_side.")
    _use_gpu(backend)
    if isinstance(filters, str):
        raise ValueError("Provide a collection of filter names.")
    allowed = frozenset(filters)
    if any(not isinstance(name, str) or not name for name in allowed):
        raise ValueError("Invalid filter name.")
    source = sys.stdin.buffer if reader is None else reader
    target = sys.stdout.buffer if writer is None else writer
    while (request := _read(source)) is not None:
        try:
            data = _request(scene, request, allowed, backend, max_side)
        except (ValueError, TypeError, OverflowError) as exc:
            target.write(_header({"version": 1, "error": str(exc)[:512]}))
        except Exception:
            # Avoid forwarding worker paths or internal exception details.
            target.write(_header({"version": 1, "error": "The worker could not render this view."}))
        else:
            target.write(_header({"version": 1, "bytes": len(data)}))
            target.write(data)
        target.flush()


class RemoteParticles:
    """Request display pixels from a particle worker over existing binary streams.

    Parameters
    ----------
    reader, writer : binary streams
        Buffered worker stdout and stdin respectively, e.g. from subprocess.Popen.

    See Also
    --------
    serve_particles : Run a worker with a preloaded scene.
    explore_particles : Use a local interactive camera.

    Notes
    -----
    Requests are synchronous. Keep the streams open between camera changes.
    The caller owns both streams and any process. Close the writer to finish
    a session. Reconnect after a truncated response.

    Examples
    --------
    Start a local worker with piped stdin and stdout and request one frame.

    >>> import subprocess, sys
    >>> from pynbodyext import viz
    >>> program = (
    ...     'from pynbodyext import viz; '
    ...     'scene = viz.particles({"pos": [[0, 0, 0]], "mass": [1]}); '
    ...     'viz.serve_particles(scene)'
    ... )
    >>> cam = viz.Camera((0, 0, 0), (0, 0, 1), 10, 10, 64)
    >>> with subprocess.Popen([sys.executable, "-c", program],
    ...                       stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
    ...     client = viz.RemoteParticles(worker.stdout, worker.stdin)
    ...     frame = client.preview(cam)
    ...     worker.stdin.close()
    ...     assert worker.wait(timeout=30) == 0
    >>> assert frame.shape == (64, 64, 3) and frame.max() > 0
    """

    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        self._reader = reader
        self._writer = writer
        self._lock = Lock()

    def preview(
        self,
        camera: Camera,
        *,
        exposure: float = 1.0,
        min_radius_px: float = 0.0,
        multiresolution: bool = False,
        cuts: _Cuts | None = None,
    ) -> np.ndarray:
        """Request a bounded [y, x, RGB] float image quantized to 8 bits per channel.

        Choose the same exposure, minimum radius, sampling and field cuts as
        ParticleScene.preview(). The worker determines the backend and allowed fields.
        """
        if not isinstance(camera, Camera) or camera.projection != "orthographic":
            raise ValueError("Choose an orthographic camera.")
        options = {
            "exposure": _number(exposure, "exposure"),
            "min_radius_px": _number(min_radius_px, "min_radius_px", allow_zero=True),
            "multiresolution": multiresolution,
            "cuts": _ranges(cuts),
        }
        request = _header({"version": 1, "camera": camera.to_dict(), "options": options})
        nx, ny = camera.resolution
        count = nx * ny * 3
        with self._lock:
            self._writer.write(request)
            self._writer.flush()
            header = _read(self._reader)
            if header is None:
                raise EOFError("The particle worker closed the connection.")
            if "error" in header:
                raise ValueError(header["error"])
            if type(header.get("bytes")) is not int or header["bytes"] != count:
                raise ValueError("The response size does not match the camera.")
            data = bytearray()
            while len(data) < count:
                chunk = self._reader.read(count - len(data))
                if not chunk:
                    raise EOFError("Incomplete particle preview.")
                data.extend(chunk)
        return np.frombuffer(data, np.uint8).reshape(ny, nx, 3) / 255.0
