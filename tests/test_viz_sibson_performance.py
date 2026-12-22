"""Exercise large Sibson neighborhoods and compare exact geometry on both paths."""

from time import process_time

import numpy as np
import pytest
from native_helpers import require_native
from test_viz_sibson import dense, reference

from pynbodyext.util.voronoi import VoronoiIndex


def test_native_remote_periodic_line_completes_without_pairwise_intersections():
    require_native()
    side = np.array([1.0, 2.0, 10.0])
    rng = np.random.default_rng(13880)
    # Reproduce the first 201-site elongated periodic case of the stress sweep.
    previous = 6 * sum((n + 16) * 3 for n in (2, 3, 6, 13, 70, 201))
    rng.bit_generator.advance(2 * previous - 3 * (201 + 16) * 3)
    sites = rng.random((201, 3)) * side
    sites[:, 1:] = 0.5 * side[1:]
    index = VoronoiIndex(sites, side)
    point = rng.random((1, 3)) * side
    # A coarse CPU-time guard against the seconds-long combinatorial blowup.
    # One query uses one thread. This leaves room for slow builds under load.
    start = process_time()
    result = dense(index, point, None)
    assert process_time() - start < 5
    assert np.count_nonzero(result) == 201
    np.testing.assert_allclose(result, reference(index, point, None), atol=1e-11)
    np.testing.assert_allclose(dense(index, point + side * [1, -3, 2], None), result, atol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_native_line_slabs_match_volume_loss_on_each_axis(axis, periodic):
    require_native()
    rng = np.random.default_rng(401)
    side = np.roll([0.01, 1.0, 2.0], axis)
    sites = np.tile(0.5 * side, (14, 1))
    sites[:, axis] = rng.random(len(sites)) * side[axis]
    bounds = None if periodic else np.array([[0.0, 0.0, 0.0], side])
    index = VoronoiIndex(sites, side if periodic else None)
    points = np.vstack([rng.random((5, 3)) * side, np.zeros(3), side])
    np.testing.assert_allclose(dense(index, points, bounds), reference(index, points, bounds), atol=5e-11)
    np.testing.assert_array_equal(dense(index, sites, bounds), np.eye(len(sites)))
    if not periodic:
        with pytest.raises(ValueError):
            dense(index, [-side], bounds)


@pytest.mark.parametrize("mode", ["diagonal", "thin", "cloud"])
def test_native_general_shapes_match_volume_loss(mode):
    require_native()
    rng = np.random.default_rng(54)
    sites = rng.random((19, 3))
    if mode == "diagonal":
        sites[:, 1:] = sites[:, 0, None] * np.array([0.7, 0.9])
    elif mode == "thin":
        sites[:, 1:] = 0.5 + 1e-8 * sites[:, 1:]
    points = rng.random((4, 3))
    for periodic in (False, True):
        index = VoronoiIndex(sites, 1.0 if periodic else None)
        box = None if periodic else np.array([[0.0] * 3, [1.0] * 3])
        np.testing.assert_allclose(dense(index, points, box), reference(index, points, box), atol=5e-11)


@pytest.mark.parametrize("periodic", [True, False])
def test_native_many_incident_faces_off_an_irregular_shell(periodic):
    require_native()
    rng = np.random.default_rng(1871)
    unit = rng.normal(size=(77, 3))
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    origin = np.array([0.96, 0.5, 0.57])
    shell = origin + (0.22 + rng.uniform(-0.0001, 0.0001, size=(77, 1))) * unit
    sites = np.vstack((shell, origin + [0.41, 0.42, 0.39]))
    index = VoronoiIndex(sites, 1.0 if periodic else None)
    box = None if periodic else np.array([[0.0] * 3, [1.5] * 3])
    points = origin + rng.uniform(-0.01, 0.01, size=(3, 3))
    actual = dense(index, points, box)
    assert np.min(np.count_nonzero(actual, axis=1)) > 60
    # A masked field at the remote generator must not contaminate the shell.
    np.testing.assert_array_equal(actual[:, -1], 0)
    np.testing.assert_allclose(actual, reference(index, points, box), atol=1e-11, rtol=0)


@pytest.mark.slow
def test_native_sibson_replays_108_geometries():
    """Repeat the FEAT-0059 sweep in the original random-stream order."""
    require_native()
    rng = np.random.default_rng(13880)
    for shape in ([1.0, 1, 1], [1.0, 2, 10], [0.01, 1.0, 2]):
        side = np.array(shape)
        for n in (2, 3, 6, 13, 70, 201):
            for finite in (True, False):
                box = np.array([[0.0, 0, 0], side]) if finite else None
                for dim in (1, 2, 3):
                    sites = rng.random((n, 3)) * side
                    sites[:, dim:] = 0.5 * side[dim:]
                    points = rng.random((16, 3)) * side
                    index = VoronoiIndex(sites, None if finite else side)
                    actual = dense(index, points, box)
                    context = f"{shape=}, {n=}, {finite=}, {dim=}"
                    if not finite:
                        shifted = dense(index, points + side * [1, 2, -1], box)
                        np.testing.assert_allclose(actual, shifted, atol=1e-11, rtol=0, err_msg=context)
                    # Rebuild all cells independently for every 201-site line query.
                    count = 16 if n == 201 and dim == 1 else 4
                    expected = reference(index, points[:count], box)
                    np.testing.assert_allclose(actual[:count], expected, atol=1e-11, rtol=0, err_msg=context)
