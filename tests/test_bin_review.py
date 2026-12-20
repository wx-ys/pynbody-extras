"""Cross-check typed postprocessing on measured, replayed and saved values."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext import calculate
from pynbodyext.calculate import Bin1D, CalculatorBase, ImagePost, ValueCodec


@pytest.fixture
def sample():
    sim = pynbody.new(star=6)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    sim["mass"] = SimArray(np.arange(1.0, 7.0), "Msol h^-1")
    sim["x"][:] = [0.2, 0.3, 1.1, 1.8, 2.2, 2.6]
    sim["y"][:] = [0.2, 1.1, 0.2, 1.1, 0.2, 1.1]
    x = Bin1D("x", edges=[0, 1, 2, 3])
    y = Bin1D("y", edges=[0, 1, 2])
    return sim, x @ y


def portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def test_registered_image_clumps_and_legacy_adapter(sample):
    from pynbodyext.properties import ImageClumps as Legacy

    sim, xy = sample
    mass = xy["mass.sum"]
    op = calculate.ImageClumps("8 Msol", connectivity=4)
    assert ImagePost.available()["clumps"] is type(op)
    plan = op(mass.image)
    assert plan.signature_key == mass.image.clumps("8 Msol", connectivity=4).signature_key
    image = mass(sim).image
    for groups in (
        op.apply(image),
        image.post.clumps(threshold="8 Msol", connectivity=4),
        CalculatorBase.from_key(plan.signature_key)(sim),
        Legacy("8 Msol", field="mass.sum", source=xy, connectivity=4)(sim),
    ):
        np.testing.assert_array_equal(groups["labels"], [[0, 1, 1], [1, 1, 1]])
        np.testing.assert_array_equal(groups["count"], [5])


def test_image_post_available_before_a_user_plugin(sample):
    sim, xy = sample
    assert "clumps" in dir(xy(sim)["count"].image.post)


def test_threshold_and_isophote_keep_cosmological_units(sample):
    sim, xy = sample
    field = xy(sim)["mass.sum"]
    for image in (field.image, portable(field).image, portable(field.image), xy["mass.sum"].image(sim)):
        np.testing.assert_array_equal(image.clumps("8 Msol")["count"], [5])
        shape = image.isophote("8 Msol", upper="16 Msol")
        # Two pixels of area (2 kpc)^2 each.
        assert float(shape["area"].in_units("kpc^2")) == pytest.approx(8.0)
        np.testing.assert_allclose(shape["centroid"].in_units("kpc"), [2.0, 2.0])


@pytest.mark.parametrize("width", [units.Unit("1000 pc"), SimArray(1000.0, "pc"), "1000 pc"])
def test_physical_image_widths_on_detached_grid(sample, width):
    sim, xy = sample
    plan = xy["mass.sum"].image
    image = portable(plan(sim))
    ref = image.psf(fwhm=0.5)
    np.testing.assert_allclose(image.psf(fwhm=width).data, ref.data)
    task = plan.smooth(sigma=width)
    replay = CalculatorBase.from_key(task.signature_key)
    np.testing.assert_allclose(replay(sim).data, image.smooth(sigma=0.5).data)


def test_profile_selection_accepts_the_same_typed_keys_as_grid_selection(sample):
    sim, _ = sample
    rings = Bin1D("rxy", edges=[0, 1, 2, 3])
    q = rings.queries.fourier(m=2, min_particles=2).amplitude
    job = rings.profile.select("count", q)
    for p in (rings(sim).profile.select("count", q), CalculatorBase.from_key(job.signature_key)(sim)):
        assert all(isinstance(key, str) for key in p.columns)
        assert list(p.columns) == ["count", rings(sim)[q].name]
        np.testing.assert_allclose(p.columns[rings(sim)[q].name], rings(sim)[q])


@pytest.mark.parametrize(
    "method",
    [
        Bin1D.__init__,
        Bin1D.__call__,
        calculate.BinNDResult.__getitem__,
        calculate.ImagePlan.psf,
        calculate.ImagePlan.gini,
        calculate.ImagePlan.clumps,
        ImagePost.apply,
        calculate.Field2D.image.fget,
        calculate.BoundPost.__init__,
    ],
)
def test_public_type_annotations_resolve(method):
    assert get_type_hints(method)


def test_bare_and_physical_thresholds_agree_after_storage(sample):
    sim, xy = sample
    image = portable(xy(sim)["mass.sum"].image)
    for group in (image.isophote(2, upper=4), image.isophote("8 Msol", upper="16 Msol")):
        assert float(group["area"].in_units("kpc^2")) == pytest.approx(8.0)
        np.testing.assert_allclose(group["centroid"].in_units("kpc"), [2.0, 2.0])


def test_offline_fit_parameters_are_in_convertible_physical_units(sample):
    sim, _ = sample
    x = Bin1D("x", edges=[0, 1, 2, 3])
    # Masses (12, 28, 44) Msol at x=(1, 3, 5) kpc.
    task = x["mass.sum"].profile.fit()
    for fit in (task(sim), portable(x(sim)["mass.sum"].profile).fit(), portable(task(sim))):
        assert float(fit.slope.in_units("Msol kpc^-1")) == pytest.approx(8.0)
        assert float(fit.intercept.in_units("Msol")) == pytest.approx(4.0)
