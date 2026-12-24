"""Check physical blocks and collective composition before the display stretch."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz


def inputs():
    rng = np.random.default_rng(527)
    return {
        "pos": SimArray(rng.normal(0, 1, (150, 3)), "kpc"),
        "mass": SimArray(rng.uniform(0, 0.7, 150), "Msol"),
        "smooth": SimArray(rng.uniform(0.01, 1.8, 150), "kpc"),
        "t": SimArray(rng.uniform(1, 7, 150), "K"),
    }


def settings():
    return {
        "smooth": "smooth",
        "color": "t",
        "color_unit": "K",
        "limits": (2, 6),
        "cmap": [[1, 0, 0], [1, 1, 1], [0, 0, 1]],
    }


def camera():
    return viz.Camera([0, 0, 0], [1, 2, 3], (3, 2), 4, (43, 37))


@pytest.mark.parametrize("coarse", [False, True])
def test_streamed_repeatable_and_fixed_colour_calibration(coarse):
    rows = inputs()
    calls = []

    def blocks():
        for chunk in np.array_split(np.arange(150), 7):
            calls.append(1)
            data = {key: value[chunk] for key, value in rows.items()}
            data["pos"] = data["pos"].in_units("pc")
            data["mass"] = data["mass"].in_units("kg")
            yield data

    scene = viz.particles(blocks, **settings())
    assert not calls
    expected = viz.particles(rows, **settings()).linear(camera(), multiresolution=coarse)
    for count in [7, 14]:
        actual = scene.linear(camera(), multiresolution=coarse)
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        assert len(calls) == count
    with pytest.raises(ValueError, match="limits"):
        viz.particles(blocks, color="t").linear(camera())
    with pytest.raises(TypeError, match="factory"):
        viz.particles(blocks(), **settings()).linear(camera())


def test_hdf5_reader_as_lazy_particle_source(tmp_path):
    import h5py

    from pynbodyext.properties import iter_hdf5_particles

    data = inputs()
    path = tmp_path / "particles.h5"
    with h5py.File(path, "w") as f:
        for name, column in data.items():
            f[name] = column

    def blocks():
        return iter_hdf5_particles(
            path, {k: k for k in data}, field_units={k: v.units for k, v in data.items()}, chunk_size=23
        )

    actual = viz.particles(blocks, **settings()).preview(camera(), min_radius_px=0.5)
    reference = viz.particles(data, **settings()).preview(camera(), min_radius_px=0.5)
    np.testing.assert_allclose(actual, reference, atol=1e-14)


def run_collective(scenes, cameras):
    # In-process implementation of mpi4py's two collective calls, with both ranks live.
    status, arrays = [None] * 2, [None] * 2
    ready = Barrier(2, timeout=10)

    class Group:
        def __init__(self, rank):
            self.rank = rank

        def allgather(self, value):
            status[self.rank] = value
            ready.wait()
            return status.copy()

        def Allreduce(self, x, result):
            arrays[self.rank] = x
            ready.wait()
            result[:] = arrays[0] + arrays[1]

    with ThreadPoolExecutor(2) as ex:
        futures = [ex.submit(scenes[i].preview, cameras[i], comm=Group(i), exposure=0.7) for i in range(2)]
        return [f.result() for f in futures]


def test_collective_folds_linear_contributions_and_reports_rank_failure():
    data = inputs()
    scenes = [viz.particles({k: v[i::2] for k, v in data.items()}, **settings()) for i in [0, 1]]
    expected = viz.particles(data, **settings()).preview(camera(), exposure=0.7)
    for image in run_collective(scenes, [camera()] * 2):
        np.testing.assert_allclose(image, expected, atol=1e-13)
    other = viz.Camera([1, 0, 0], [1, 2, 3], (3, 2), 4, (43, 37))
    with pytest.raises(ValueError, match="camera"):
        run_collective(scenes, [camera(), other])
    data["mass"][1] = -1
    with pytest.raises(ValueError, match="rank 1"):
        run_collective([scenes[0], viz.particles(data, **settings())], [camera()] * 2)


def test_nonreplayable_colour_settings_are_explicit():
    with pytest.raises(ValueError, match="limits"):
        run_collective([viz.particles(inputs(), color="t")] * 2, [camera()] * 2)
    with pytest.raises(ValueError, match="multiresolution"):
        viz.particles(inputs()).linear(camera(), multiresolution="False")
    with pytest.raises(ValueError, match="field"):
        viz.particles(lambda: [inputs()], smooth=np.ones(150)).linear(camera())


def test_ranks_must_share_colour_calibration():
    data = inputs()
    first = viz.particles(data, **settings())
    other = viz.particles(data, **{**settings(), "limits": (1, 4)})
    with pytest.raises(ValueError, match="settings"):
        run_collective([first, other], [camera()] * 2)


def test_scaled_rgb_and_temperature_bounds():
    data = {"pos": [[0, 0, 0]], "mass": [1], "rgb": SimArray([[0.2, 0.4, 0.6]], "0.01"), "t": SimArray([500.0], "K")}
    cam = viz.Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    np.testing.assert_allclose(viz.particles(data, color="rgb").linear(cam), [[[0.002, 0.004, 0.006]]])
    bounds = SimArray([0.4, 0.6], "1000 K")
    scene = viz.particles(data, color="t", limits=bounds, color_unit="K", cmap=[[0, 0, 0], [1, 1, 1]])
    np.testing.assert_allclose(scene.linear(cam), 0.5)
    with pytest.raises(ValueError, match="bare"):
        scene.linear(cam, cuts={"t": bounds})
