"""Linear Voronoi reconstruction, conservative path integration and local extrema."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.volume import Camera, TransferFunction, VoronoiVolume


def test_reference_positions_and_supplied_gradients_have_units_and_are_detached():
    scene = VoronoiVolume([[0, 0, 0]], values=SimArray([10.0], "K"))
    grad = SimArray([[0.0, 0, 0.002]], "K pc^-1")
    reference = SimArray([[0.0, 0, 500]], "pc")
    linear = scene.with_gradients(gradients={"values": grad}, reference_points=reference, limit=False)
    grad[:] = 0
    reference[:] = 0
    camera = Camera([0, 0, 1], [0, 0, 1], 1, 2, (3, 2))
    result = linear.project(camera)
    assert result.units.ratio("K kpc") == pytest.approx(1)
    np.testing.assert_allclose(result.data, 22)
    np.testing.assert_allclose(scene.project(camera).data, 20)
    np.testing.assert_allclose(linear.project(camera, statistic="mean").data, 11)
    scene["values"][:] = 0
    np.testing.assert_allclose(linear.project(camera).data, 22)


def test_local_fits_reproduce_affine_fields_and_weighted_moments_on_oblique_rays():
    rng = np.random.default_rng(341)
    sites = rng.normal(size=(37, 3))
    refs = sites + rng.uniform(-0.02, 0.02, size=sites.shape)
    a = np.array([2.0, -1.0, 0.5])
    b = np.array([0.5, 0.3, 0.75])
    base = VoronoiVolume(sites, values=12 + refs @ a, mass=10 + refs @ b)
    scene = base.with_gradients("values", "mass", neighbors=9, limit=False, reference_points=refs)
    camera = Camera.perspective([0, 0, -3], [0.3, 0.1, 1], (41, 34), 5, (7, 6), near=0.5)
    start, end = camera.rays()
    mid, delta = (start + end) / 2, end - start
    f, w = 12 + mid @ a, 10 + mid @ b
    expected = f + (delta @ a) * (delta @ b) / (12 * w)
    for batch in (1, 13, 256):
        integral = scene.project(camera, batch_size=batch)
        mean = scene.project(camera, statistic="mean", weight_field="mass", batch_size=batch)
        np.testing.assert_allclose(integral.data, 5 * f.reshape(7, 6).T, atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(mean.data, expected.reshape(7, 6).T, atol=1e-12, rtol=1e-13)


def test_local_extrema_limit_and_positive_weights_split_at_their_crossings():
    scene = VoronoiVolume([[0, 0, 0], [10, 0, 0]], values=[2, 5], weight=[0, 10])
    limited = scene.with_gradients(gradients={"values": [[2, 0, 0], [2, 0, 0]]})
    linear = limited.with_gradients("weight", limit=False)
    # x in [-0.5, 2.5], f = clip(2+2x, 2, 5) and usable weight = max(x, 0).
    for sign in (1, -1):
        camera = Camera([1, 0, 0], [sign, 0, 0], 0.5, 3, 1)
        np.testing.assert_allclose(linear.project(camera).data, 11.25)
        weighted = linear.project(camera, statistic="mean", weight_field="weight")
        np.testing.assert_allclose(weighted.data, 14.5 / 3.125)
        np.testing.assert_allclose(linear.project(camera, statistic="coverage").data, 1)
    negative = Camera([-1, 0, 0], [1, 0, 0], 1, 1, 1)
    assert np.isnan(linear.project(negative, statistic="mean", weight_field="weight").data).all()


def test_sparse_fit_ignores_missing_neighbors_and_preserves_missing_sites():
    missing = np.ma.array([1.0, 3.0, 99.0], mask=[False, False, True])
    sites = [[0, 0, 0], [0, 0, 1], [0, 0, 2]]
    scene = VoronoiVolume(sites, values=missing, isolated=[np.nan, 4, np.inf])
    fitted = scene.with_gradients("values", "isolated", limit=False)
    camera = Camera([0, 0, 1], [0, 0, 1], 1, 3, (2, 3))
    np.testing.assert_allclose(fitted.project(camera).data, 4)
    np.testing.assert_allclose(fitted.project(camera, statistic="coverage").data, 2 / 3)
    np.testing.assert_allclose(fitted.project(camera, field="isolated").data, 4)
    np.testing.assert_allclose(fitted.project(camera, field="isolated", statistic="coverage").data, 1 / 3)


def test_periodic_fit_uses_neighbor_images_and_reference_follows_the_generator():
    scene = VoronoiVolume([[9.8, 0, 0], [0.3, 0, 0]], values=[2.0, 3.0], boxsize=[10, 8, 6])
    fitted = scene.with_gradients("values", limit=False)
    for offset in (0, -10, 20):
        camera = Camera([offset + 0.2, 0, 0], [1, 0, 0], 1, 0.4, 1)
        np.testing.assert_allclose(fitted.project(camera, statistic="mean").data, 2.8)
    # The reference follows the generator image at -0.2, even when another
    # image of the reference itself would be closer to the midpoint.
    single = VoronoiVolume([[9.8, 0, 0]], values=[10.0], boxsize=10)
    shifted = single.with_gradients(gradients={"values": [[1, 0, 0]]}, reference_points=[[0.3, 0, 0]], limit=False)
    camera = Camera([-4.9, 0, 0], [1, 0, 0], 1, 0.2, 1)
    np.testing.assert_allclose(shifted.project(camera, statistic="mean").data, 4.8)


def test_periodic_gradient_uses_the_same_image_convention_on_translated_faces():
    gas = VoronoiVolume([[0, 0, 0]], values=[2.0], boxsize=2)
    linear = gas.with_gradients(gradients={"values": [[1, 0, 0]]}, limit=False)
    transfer = TransferFunction().constant(color="red", weight_field="values", reference=1)
    for x in (-1, 1, 3):
        camera = Camera([x, 0, 0], [0, 0, 1], 1, 1, 1)
        # On a plane shared by two images, select displacement -L/2.
        np.testing.assert_allclose(linear.project(camera).data, 1)
        np.testing.assert_allclose(linear.render(camera, transfer).rgb[0, 0], [1, 0, 0])


@pytest.mark.data
def test_agora_midpoint_samples_converge_to_the_clipped_density_integral(_test_data):
    sim = pynbody.load(_test_data / "arepo" / "agora_100.hdf5")
    sim.physical_units()
    gas = sim.gas
    center = gas["pos"][np.argmin(gas["phi"])]
    camera = Camera(center, [0.2, -0.4, 1], [18, 12], 36, (18, 12))
    scene = VoronoiVolume.from_gas(gas, "rho").with_gradients("rho")
    transfer = TransferFunction().constant(color="white", weight_field="rho", reference="1e8 Msol kpc^-3")
    column = scene.project(camera, field="rho").data / 1e8
    assert np.all(column > 0)
    errors = []
    for n in (1, 4, 16):
        frame = scene.render(camera, transfer, samples_per_cell=n, batch_size=64)
        np.testing.assert_allclose(frame.coverage, 1, rtol=1e-12)
        errors.append(np.abs(frame.rgb[..., 0] - column).sum() / column.sum())
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 5e-4


@pytest.mark.parametrize(
    "gradient",
    [
        [[1, 2]],
        [[np.nan, 0, 0]],
        np.ma.array([[1, 0, 0]], mask=[[True, False, False]]),
        SimArray([[1, 2, 3]], "km s^-1"),
    ],
)
def test_invalid_supplied_gradient(gradient):
    scene = VoronoiVolume([[0, 0, 0]], values=[2.0])
    with pytest.raises(ValueError):
        scene.with_gradients(gradients={"values": gradient})


def test_gradient_validation():
    scene = VoronoiVolume([[0, 0, 0]], values=[2.0])
    for count in (False, 1.5, -2, 0):
        with pytest.raises(ValueError):
            scene.with_gradients("values", neighbors=count)
    with pytest.raises(ValueError):
        scene.with_gradients()
    with pytest.raises(ValueError):
        scene.with_gradients("values", gradients={"values": [[0, 0, 0]]})
    with pytest.raises(KeyError):
        scene.with_gradients("missing")
    with pytest.raises(ValueError):
        scene.with_gradients("values", reference_points=[[0, np.nan, 1]])
    with pytest.raises(ValueError):
        scene.with_gradients("values", reference_points=[0, 0, 1])


def test_limited_fit_across_a_density_jump_respects_the_local_baseline():
    # A high density immediately next to a diffuse local minimum must
    # not paint the interior of the diffuse cell with the peak density.
    sites = [[-2, 0, 0], [0, 0, 0], [1, 0, 0]]
    camera = Camera([0.25, 0, 0], [1, 0, 0], 0.1, 0.4, 1)
    for low, expected in ((2, 1), (0, 1.125)):
        volume = VoronoiVolume(sites, values=[low, 1, 1.0e8])
        fit = volume.with_gradients("values", neighbors=2)
        # The symmetric change over the largest baseline (2 kpc) may
        # reach at most 0 and 1 respectively, i.e. slopes 0 and 0.5.
        np.testing.assert_allclose(fit.project(camera, statistic="mean").data, expected)
        assert volume.with_gradients("values", limit=False).project(camera).data.item() > 1e5


def test_chord_midpoints_do_not_lose_short_rays_after_long_ones():
    from pynbodyext.imaging.volume.gradients import _midpoints

    start = np.array([[0, 0, 0], [4, 0, 0]])
    end = np.array([[0, 0, 1e16], [2, 0, 0]])
    mid, direction = _midpoints(start, end, np.array([1e16, 0.5, 1.5]), np.array([0, 1, 3]))
    np.testing.assert_allclose(mid, [[0, 0, 5e15], [3.75, 0, 0], [2.75, 0, 0]])
    np.testing.assert_allclose(direction, [[0, 0, 1], [-1, 0, 0], [-1, 0, 0]])
