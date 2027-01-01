"""Projection of regular light-cone shells with and without detailed chords."""

from math import fsum

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.analysis import lightcone
from pynbodyext.kernels import grid_rays


@pytest.mark.parametrize("path", ["comoving", "proper"])
def test_batched_shells_match_ordered_segments(monkeypatch, path):
    require_native()
    redshifts = {9: 0.12, 8: 0.37, 7: 0.63, 6: 0.85}
    rng = np.random.default_rng(734)
    field = rng.random((4, 3, 5), dtype=np.float32)[:, ::-1]
    field[1] = np.nan
    field.flags.writeable = False

    def frame(data, unit):
        return {
            "axes": tuple("zxy"),
            "edges": tuple(SimArray(np.linspace(0, 1, n + 1) ** 2 * 1e6, "kpc") for n in field.shape),
            "periodic": True,
            "values": SimArray(data, unit, copy=False),
        }

    frames = {9: frame(field, "K"), 8: frame(np.full(field.shape, np.nan), "K"), 6: frame(1000 * field, "1e-3 K")}

    def project(segments):
        return lightcone.lightcone_projection(
            frames,
            redshifts,
            1,
            cosmology={"omegaM0": 0.0, "omegaL0": 1.0, "h": 0.7},
            normal=[-1, 2, 3],
            observer=[1e5, -4e5, 0],
            fov=35.0,
            resolution=(5, 7),
            coordinates="comoving",
            path=path,
            segments=segments,
        )

    reference = project(True)
    kernel = grid_rays._native_projection()
    calls = []

    def checked(*args):
        calls.append(np.shares_memory(args[4], field))
        return kernel(*args)

    monkeypatch.setattr(grid_rays, "_native_projection", lambda: checked)
    monkeypatch.setattr(grid_rays, "_RAY_BATCH_SIZE", 11)
    actual = project(False)
    assert calls == [True] * 4 + [False] * 8
    assert "segments" not in actual
    assert np.isnan(actual["shell_integral"][1:3]).all()
    assert np.isfinite(actual["integral"]).all()
    monkeypatch.setattr(grid_rays, "_native_projection", lambda: None)
    fallback = project(False)
    for key in (
        "shell_geometric_length",
        "shell_valid_length",
        "shell_coverage",
        "shell_integral",
        "valid_length",
        "coverage",
        "integral",
    ):
        for result in (actual, fallback):
            assert result[key].units == reference[key].units
            np.testing.assert_allclose(result[key], reference[key], rtol=5e-13, atol=1e-14, err_msg=key)


def test_signed_shell_replays_with_the_proper_length_scale():
    require_native()
    cosmology = {"omegaM0": 0.0, "omegaL0": 1.0, "h": 0.7}
    shells = lightcone.lightcone_shells({8: 1.0}, 1.0, cosmology=cosmology)
    distance = float(shells["distance_edges"][-1])
    grid = {
        "axes": tuple("xyz"),
        "edges": (np.linspace(0, distance, 4), np.arange(2.0), np.arange(2.0)),
        "values": SimArray(np.array([1e20, 1, -1e20])[:, None, None], "km s^-1"),
    }

    def project(segments):
        return lightcone.lightcone_projection(
            {8: grid},
            {8: 1.0},
            1.0,
            cosmology=cosmology,
            normal=[1, 0, 0],
            fov=10.0,
            resolution=1,
            observer=[0, 0.5, 0.5],
            coordinates="comoving",
            path="proper",
            segments=segments,
        )

    reference = project(True)
    actual = project(False)
    chords = reference["segments"]
    expected = fsum(np.asarray(chords["length"]) * np.asarray(chords["values"]))
    np.testing.assert_array_equal(reference["shell_integral"], expected)
    for key in ("shell_integral", "integral", "shell_valid_length", "valid_length"):
        np.testing.assert_array_equal(actual[key], reference[key])
