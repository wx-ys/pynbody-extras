"""Analytic cells, independent half-space clips and ordered Voronoi transport."""

from itertools import product

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume


def clipped(sites, a, b, side):
    """Intersect each site's pairwise half-spaces, independent of the k-d tree."""
    ids = np.arange(len(sites))
    if side is not None:
        shifts = np.array(list(product(range(-1, 2), repeat=3))) * side
        sites = (sites + shifts[:, None, :]).reshape(-1, 3)
        ids = np.tile(ids, len(shifts))
    parts = []
    for i, p in enumerate(sites):
        diff = sites - p
        denom = diff @ (b - a)
        numer = np.sum(diff * ((sites + p) / 2 - a), axis=1)
        if np.any((denom == 0) & (numer < 0)):
            continue
        t = numer / np.where(denom == 0, 1, denom)
        low = t[denom < 0].max(initial=0)
        high = t[denom > 0].min(initial=1)
        if high > low:
            parts.append((low, ids[i], (high - low) * np.linalg.norm(b - a)))
    result = np.array(sorted(parts))
    return result[:, 1].astype(int), result[:, 2]


@pytest.mark.parametrize("side", [None, np.array([2, 3, 4])])
def test_chords_agree_with_independent_clipping(side):
    rng = np.random.default_rng(2201)
    sites = rng.random((7, 3)) * [2, 3, 4]
    scene = VoronoiVolume(sites, boxsize=side, values=np.arange(len(sites)))
    for a, b in rng.uniform(-0.4, 1.4, (12, 2, 3)) * [2, 3, 4]:
        idx, dl = scene.chords(a, b)
        expected, lengths = clipped(sites, a, b, side)
        assert dl.units.ratio("kpc") == 1
        np.testing.assert_array_equal(idx, expected)
        np.testing.assert_allclose(dl, lengths, atol=1e-13)
        rev, backward = scene.chords(b, a)
        np.testing.assert_array_equal(rev[::-1], idx)
        np.testing.assert_allclose(backward[::-1], dl, atol=1e-13)


def test_periodic_image_identity_and_multibox_ray():
    scene = VoronoiVolume([[0, 0, 0], [1, 0, 0]], boxsize="2 kpc", values=[3, 1])
    idx, dl = scene.chords([0, 0, 0], [4, 0, 0])
    np.testing.assert_array_equal(idx, [0, 1, 0, 1, 0])
    np.testing.assert_allclose(dl, [0.5, 1, 1, 1, 0.5])
    cam = Camera([2, 0, 0], [1, 0, 0], 0.5, 4, (2, 3))
    np.testing.assert_allclose(scene.project(cam).data, 8)


def test_very_narrow_cell_and_tied_vertex():
    x = [-1, -1e-7, 0, 1e-7, 1]
    scene = VoronoiVolume([[v, 0, 0] for v in x], values=x)
    idx, dl = scene.chords([-1, 0, 0], [1, 0, 0])
    np.testing.assert_array_equal(idx, np.arange(5))
    assert dl[2] == pytest.approx(1e-7, abs=1e-15)
    corner = VoronoiVolume([[0, 1, 0], [-1, 0, 0], [1, 0, 0]], values=[0, 1, 2])
    idx, dl = corner.chords([-1, 0, 0], [1, 0, 0])
    np.testing.assert_array_equal(idx, [1, 2])
    np.testing.assert_allclose(dl, [1, 1])


def test_order_units_detachment_and_missing_values():
    sites = SimArray([[0.0, 0, -500], [0, 0, 500]], "pc")
    temp = SimArray([100.0, 400.0], "K")
    field = np.ma.array(temp, mask=[False, True])
    scene = VoronoiVolume(sites, hot=temp, masked=field, opacity=[1, 1])
    sites[:] = 0
    temp[:] = 0
    front, back = [Camera([0, 0, 0], [0, 0, z], 2, 2, (3, 2)) for z in (1, -1)]
    column = scene.project(front, field="hot")
    assert column.units.ratio("K kpc") == 1 and column.shape == (2, 3)
    np.testing.assert_allclose(column.data, 500)
    np.testing.assert_allclose(scene.project(front, field="masked").data, 100)
    np.testing.assert_allclose(scene.project(front, field="masked", statistic="coverage").data, 0.5)
    tf = TransferFunction().constant(color="red", weight_field="hot", reference="100 K").opacity("opacity", reference=1)
    f = scene.render(front, tf, batch_size=2)
    r = scene.render(back, tf)
    np.testing.assert_allclose(f.rgb[:, :, 0], (1 + 4 / np.e) * (1 - 1 / np.e))
    np.testing.assert_allclose(r.rgb[:, :, 0], (4 + 1 / np.e) * (1 - 1 / np.e))
    np.testing.assert_allclose(f.transmittance, np.exp(-2))
    masked = scene.render(front, TransferFunction().constant(color="white", weight_field="masked", reference="100 K"))
    np.testing.assert_allclose(masked.rgb, 1)
    np.testing.assert_allclose(masked.coverage, 0.5)


def test_perspective_batch_and_axis_conventions():
    rng = np.random.default_rng(9)
    scene = VoronoiVolume(rng.normal(size=(33, 3)), values=rng.random(33))
    cam = Camera.perspective([0, 0, -3], [0, 0, 1], (60, 50), 6, (7, 5), near=0.1)
    tf = TransferFunction().constant(color="white", weight_field="values", reference=1)
    projected = scene.project(cam)
    frame = scene.render(cam, tf, batch_size=4)
    assert frame.rgb.shape == (5, 7, 3)
    np.testing.assert_allclose(frame.rgb[..., 0], projected.data)
    np.testing.assert_allclose(frame.rgb, scene.render(cam, tf).rgb)
    np.testing.assert_allclose(frame.coverage, 1)
    for i, (a, b) in enumerate(zip(*cam.rays(), strict=True)):
        idx, lengths = scene.chords(a, b)
        assert projected.data[i % 5, i // 5] == pytest.approx(np.asarray(lengths) @ np.asarray(scene["values"])[idx])


def test_validation_and_empty_coverage():
    for sites in ([], [[1, 2]], [[1, 0, np.nan]], [[1, 2, 3]] * 2):
        with pytest.raises(ValueError):
            VoronoiVolume(sites, values=np.ones(len(sites)))
    with pytest.raises(ValueError):
        VoronoiVolume([[0, 0, 0], [2, 0, 0]], boxsize=2, values=[1, 1])
    with pytest.raises(ValueError):
        VoronoiVolume([[1, 2, 3]], values=[1, 2])
    with pytest.raises(ValueError):
        VoronoiVolume([[1, 2, 3]], boxsize=-1, values=[1])
    cam = Camera([0, 0, 0], [1, 0, 0], 1, 1, 2)
    missing = VoronoiVolume([[1, 2, 3]], values=[np.nan])
    with pytest.raises(ValueError):
        missing.chords([1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError):
        missing.project(cam, batch_size=0)
    assert np.isnan(missing.project(cam).data).all()
    tf = TransferFunction().constant(color="white", weight_field="values", reference=1)
    empty = missing.render(cam, tf)
    np.testing.assert_array_equal(empty.rgb, 0)
    np.testing.assert_array_equal(empty.coverage, 0)
    np.testing.assert_array_equal(empty.transmittance, 1)


def test_weighted_mean_does_not_change_column():
    scene = VoronoiVolume([[0, 0, -1], [0, 0, 1]], values=SimArray([1, 9], "K"), mass=[3, 1])
    camera = Camera([0, 0, 0], [0, 0, 1], 1, 4, 3)
    mean = scene.project(camera, statistic="mean", weight_field="mass", batch_size=2)
    assert mean.units.ratio("K") == 1
    np.testing.assert_allclose(mean.data, 3)
    np.testing.assert_allclose(scene.project(camera, statistic="mean").data, 5)
    np.testing.assert_allclose(scene.project(camera).data, 20)
    with pytest.raises(ValueError, match="weight"):
        scene.project(camera, weight_field="mass")
    with pytest.raises(ValueError, match="mean"):
        scene.project(camera, statistic="unknown")
