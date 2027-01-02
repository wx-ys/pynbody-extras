"""Batched grid projections against the ordered single-ray implementation."""

import math

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.kernels import grid_rays as rays


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_off_axis_borrows_strided_fields_and_matches_scalar(monkeypatch, periodic, weighted):
    require_native()
    kernel = rays._native_projection()
    assert kernel is not None
    rng = np.random.default_rng(3741)
    data = rng.normal(size=(7, 12, 5)).astype(np.float32)[::-1, ::2, :]
    weight = rng.uniform(size=(5, 6, 7)).T
    data[::3, ::2, :] = np.nan
    weight[0, :, :] = 0
    weight[1, :, :] = np.inf
    weight[2, :, :] = np.nan
    data.flags.writeable = weight.flags.writeable = False
    grid = {
        "axes": tuple("zxy"),
        "edges": tuple(np.linspace(0, 1, n + 1) ** 2 for n in data.shape),
        "values": SimArray(data, "K", copy=False),
        "mass": SimArray(weight, "Msol", copy=False),
        "periodic": periodic,
    }
    calls = []

    def checked(*args):
        assert np.shares_memory(data, args[4])
        if weighted:
            assert np.shares_memory(weight, args[5])
        result = kernel(*args)
        assert result is not None
        calls.append(len(args[6]))
        return result

    def project():
        return rays.off_axis_projection(
            grid, [0.5] * 3, [-1, 2, 3], [1.7, 2.3], "5100 pc", (13, 11), weight_field="mass" if weighted else None
        )

    monkeypatch.setattr(rays, "_native_projection", lambda: checked)
    actual = project()
    assert calls == [13 * 11]
    monkeypatch.setattr(rays, "_native_projection", lambda: None)
    reference = project()
    for key in rays._units(grid["values"], grid["mass"] if weighted else None):
        assert actual[key].units == reference[key].units
        np.testing.assert_allclose(actual[key], reference[key], rtol=3e-13, atol=2e-14, err_msg=key)


@pytest.mark.parametrize("right", [False, True])
def test_corner_hits_invalid_weights_and_first_peak(right):
    require_native()
    field = np.full((2, 2, 2), 1e12)
    field[0, 0, 0] += 2
    field[1, 1, 1] += 2
    grid = {
        "axes": tuple("xyz"),
        "edges": (np.arange(3.0),) * 3,
        "include_rightmost": (right, True, True),
        "values": np.ma.array(field, mask=field < 0),
        "weight": np.zeros_like(field),
    }
    grid["values"].mask[1, 1, 0] = True
    grid["weight"][1] = np.nan
    grid["weight"][0, 0, :] = 1
    src, data, weight = rays._sources(grid, "values", "weight")
    starts = np.array([[-1, -1, -1], [3, 3, 3], [2, 1, 0], [0, 0, 0], [4, 4, 4]], dtype=float)
    ends = np.array([[3, 3, 3], [-1, -1, -1], [2, 1, 2], [0, 0, 2], [4, 4, 5]], dtype=float)
    actual = rays._project_rays(src, data, weight, starts, ends)
    assert actual is not None
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        expected = rays.grid_ray(grid, a, b, weight_field="weight")
        for key in rays._units(data, weight):
            np.testing.assert_allclose(actual[key][i], expected[key], rtol=2e-15, err_msg=key)
    assert actual["peak_depth"][0] == actual["peak_depth"][1] == pytest.approx(1.5 * np.sqrt(3))
    assert actual["variance"][3] == 1


def test_native_rejects_inconsistent_buffers():
    require_native()
    kernel = rays._native_projection()
    assert kernel is not None
    args = ((np.arange(3.0),) * 3, (0, 1, 2), (True,) * 3, False)
    field = np.ones((2, 2, 2))
    a, b = np.zeros((1, 3)), np.ones((1, 3))
    with pytest.raises(ValueError):
        kernel(*args, field[:1], None, a, b)
    with pytest.raises(ValueError):
        kernel(*args, field, field[:1], a, b)
    with pytest.raises(ValueError):
        kernel(*args, field, None, a, b[:, :2])
    with pytest.raises(ValueError):
        kernel(*args, field, None, a, a)
    with pytest.raises(ValueError):
        kernel(args[0], (1, 2, 3), *args[2:], field, None, a, b)


def test_batches_preserve_tiny_dispersion_at_large_offset(monkeypatch):
    require_native()
    rng = np.random.default_rng(724)
    shape = (5, 8, 13)
    grid = {
        "axes": tuple("xyz"),
        "edges": tuple(np.linspace(0, 1, n + 1) ** 1.4 for n in shape),
        "values": 1e12 + rng.normal(size=shape),
        "weight": rng.random(size=shape),
    }

    def project():
        return rays.off_axis_projection(grid, [0.5] * 3, [3, 2, -1], 0.75, 1.3, (5, 4), weight_field="weight")

    monkeypatch.setattr(rays, "_RAY_BATCH_SIZE", 7)
    actual = project()
    monkeypatch.setattr(rays, "_native_projection", lambda: None)
    reference = project()
    np.testing.assert_allclose(actual["variance"], reference["variance"], rtol=1e-12, atol=1e-14)


def test_regular_constant_grid_stays_native_and_output_is_borrowed(monkeypatch):
    require_native()
    kernel = rays._native_projection()
    assert kernel is not None
    outputs = []

    def checked(*args):
        result = kernel(*args)
        outputs.append(result)
        return result

    def unexpected(*_):
        pytest.fail("A regular constant grid should not require scalar replay")

    monkeypatch.setattr(rays, "_native_projection", lambda: checked)
    monkeypatch.setattr(rays, "_chords", unexpected)
    grid = {"axes": tuple("xyz"), "edges": (np.arange(9.0),) * 3, "values": np.full((8, 8, 8), 1e6)}
    result = rays.off_axis_projection(grid, [4.0] * 3, [1, 2, 3], 3.0, 5.0, (3, 4))
    for name, column in outputs[0].items():
        assert np.shares_memory(result[name], column)
    np.testing.assert_allclose(result["mean"], 1e6)
    np.testing.assert_allclose(result["variance"], 0, atol=1e-14)


@pytest.mark.parametrize("weighted", [False, True])
def test_only_cancelling_rays_replay_ordered_products(monkeypatch, weighted):
    require_native()
    # When weighted, only the weighted mean suffers cancellation.
    values = np.array([[1e20, 1], [1, 2], [-1e20 if not weighted else -5e19, 3]])[:, :, None]
    grid = {
        "axes": tuple("xyz"),
        "edges": (np.arange(4.0), np.arange(3.0), np.arange(2.0)),
        "values": values,
        "mass": np.broadcast_to(np.array([1.0, 1.0, 2.0])[:, None, None], values.shape),
    }
    weight = "mass" if weighted else None
    reference = rays.grid_ray(grid, [0, 0.5, 0.5], [3, 0.5, 0.5], weight_field=weight)
    trace = rays._chords
    replay = []

    def record(source, a, b):
        replay.append(a)
        return trace(source, a, b)

    monkeypatch.setattr(rays, "_chords", record)
    maps = rays.off_axis_projection(grid, [1.5, 1, 0.5], [1, 0, 0], [1, 2], 3, [1, 2], weight_field=weight)
    for key in ("mean", "integral", "variance"):
        np.testing.assert_array_equal(maps[key][0, 0], reference[key])
    assert len(replay) == 1


@pytest.mark.parametrize("terms", [[1.0, 2.0, 3.0, 4.0], [1e16, 1.0, -1e16, 1.0], [1e16, 1.0, -1e16, 0.0]])
def test_signed_unit_chords_keep_the_compensated_integral(monkeypatch, terms):
    require_native()
    edges = (np.arange(2.0), np.arange(2.0), np.arange(5.0))
    data = np.array(terms).reshape(1, 1, 4)
    grid = {"axes": tuple("xyz"), "edges": edges, "values": data}
    start, end = np.array([[0.5, 0.5, 0.0]]), np.array([[0.5, 0.5, 4.0]])
    raw = rays._native_projection()(edges, (0, 1, 2), (True,) * 3, False, data, None, start, end)
    expected = math.fsum(terms)
    assert raw["integral"][0] == expected

    def integral():
        return rays.off_axis_projection(grid, [0.5, 0.5, 2.0], [0, 0, 1], 1.0, 4.0, (1, 1))["integral"][0, 0]

    assert integral() == expected
    monkeypatch.setattr(rays, "_native_projection", lambda: None)
    assert integral() == expected
