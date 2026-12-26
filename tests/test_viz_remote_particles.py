"""Use the wire protocol over a local duplex stream with no network service."""

import io
import json
import socket
import threading
from contextlib import contextmanager

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from pynbodyext import viz


def source():
    return viz.particles(
        {"pos": [[-0.5, 0, 0], [0.5, 0, 0]], "mass": [0.5, 1], "temp": [2.0, 7.0]},
        color="temp",
        limits=(2, 7),
        cmap=[[0, 0, 1], [1, 0, 0]],
    )


def camera():
    return viz.Camera([0, 0, 0], [0, 0, 1], (2, 1), 2, (20, 10))


@contextmanager
def remote():
    with pair() as (client, server, a):
        worker = threading.Thread(
            target=viz.serve_particles,
            kwargs={"scene": source(), "reader": server, "writer": server, "filters": ("temp",), "max_side": 32},
            daemon=True,
        )
        worker.start()
        try:
            yield viz.RemoteParticles(client, client)
        finally:
            a.shutdown(socket.SHUT_WR)
            worker.join(timeout=3)
            assert not worker.is_alive()


@contextmanager
def pair():
    a, b = socket.socketpair()
    with a, b, a.makefile("rwb") as client, b.makefile("rwb") as server:
        a.settimeout(5)
        yield client, server, a


def test_repeat_remote_requests_cuts_exposure_and_bounds():
    with remote() as r:
        cam = camera()
        with pytest.raises(ValueError, match="filter"):
            r.preview(cam, cuts={"mass": [0, 1]})
        with pytest.raises(ValueError, match="resolution"):
            r.preview(viz.Camera([0, 0, 0], [0, 0, 1], 1, 1, 64))
        for options in (
            {},
            {"cuts": {"temp": (2, 7)}, "exposure": 0.03},
            {"min_radius_px": 1.2, "multiresolution": True},
        ):
            actual = r.preview(cam, **options)
            assert actual.shape == (10, 20, 3)
            np.testing.assert_allclose(actual, source().preview(cam, **options), atol=0.5 / 255 + 1e-12)
        image = r.preview(cam, cuts={"temp": [2.0, 7.0]})
        assert image[..., 2].max() > 0 and image[..., 0].max() == 0
        assert r.preview(cam)[..., 0].max() > 0


def test_local_display_mask_is_per_block_and_reversible():
    data = {"pos": [[-0.5, 0, 0], [0.5, 0, 0]], "mass": [1, 1], "temp": [2.0, 7.0]}
    scene = viz.particles(lambda: [data, data])
    actual = scene.linear(camera(), cuts={"temp": (2.0, 7.0)})
    assert actual[..., 0].sum() == pytest.approx(200)
    assert scene.linear(camera())[..., 0].sum() == pytest.approx(400)
    for invalid in ({"temp": (7, 2)}, {"temp": (np.nan, 7)}, {"pos": (1, 2)}, ["temp"]):
        with pytest.raises(ValueError):
            scene.linear(camera(), cuts=invalid)


def test_protocol_rejects_unexpected_options_before_rendering():
    body = {"version": 1, "camera": camera().to_dict(), "options": {"path": "X"}}
    stream = io.BytesIO((json.dumps(body) + "\n").encode())
    output = io.BytesIO()
    viz.serve_particles(source(), reader=stream, writer=output)
    assert "error" in json.loads(output.getvalue())
    with pytest.raises((ValueError, EOFError)):
        viz.RemoteParticles(io.BytesIO(b'{"bytes":1}\n'), io.BytesIO()).preview(camera())


def test_worker_failure_keeps_source_details_private():
    def source_failure():
        raise ValueError("private path")

    request = {"version": 1, "camera": camera().to_dict(), "options": {}}
    stream = io.BytesIO((json.dumps(request) + "\n").encode())
    output = io.BytesIO()
    viz.serve_particles(viz.particles(source_failure), reader=stream, writer=output)
    error = json.loads(output.getvalue())["error"]
    assert "worker" in error and "private" not in error


def test_remote_matplotlib_events_and_refinement():
    with remote() as r:
        fig = Figure()
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        viewer = viz.explore_particles(r, camera(), preview_size=10)
        viewer.show(ax=ax)
        assert len(ax.images) == 1
        viewer.select(temp=(1, 3))
        viewer.set_exposure(0.01)
        viewer.rotate(10)
        assert not np.allclose(viewer.camera.normal, camera().normal)
        viewer.pan(0.1, 0.2)
        assert not np.allclose(viewer.camera.center, camera().center)
        timer = viewer._canvas.timer
        timer._on_timer()
        assert timer.callbacks
        assert ax.images[0].get_array().shape == (10, 20, 3)
        px, py = ax.transData.transform((0, 0))
        canvas.callbacks.process("scroll_event", MouseEvent("scroll_event", canvas, px, py, step=1))
        assert np.ptp(viewer.camera.edges[0]) < 2
        viewer.home()
        assert viewer.camera.to_dict() == camera().to_dict()
        viewer.disconnect()
        viewer.disconnect()
        canvas.callbacks.process("scroll_event", MouseEvent("scroll_event", canvas, px, py, step=1))
        assert viewer.camera.to_dict() == camera().to_dict()
