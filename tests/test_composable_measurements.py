"""Value, recipe and portable paths for typed measurements (ADR-033)."""

from dataclasses import dataclass

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import (
    Bin1D,
    Bin2D,
    Bin3D,
    CalculatorBase,
    Gini,
    ImagePost,
    PSF,
    Post,
    ProfilePost,
    ProfileData,
    Pipeline,
    calculator_from_signature,
)
from pynbodyext.calculate.store.codec import ValueCodec


@pytest.fixture
def sim():
    s = pynbody.new(star=12)
    s["pos"] = SimArray([(x + 0.5, y + 0.5, 0.0) for x in range(4) for y in range(3)], "kpc")
    s["mass"] = SimArray(np.arange(1.0, 13.0), "Msol")
    return s


def axes():
    return Bin1D("x", 0, 4, 4), Bin1D("y", 0, 3, 3)


@dataclass(frozen=True)
class Times(Post[float, float], name="measurement_times", version=1):
    factor: float

    def process(self, value: float) -> float:
        return value * self.factor


def portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def test_post_and_image_recipe(sim):
    x, y = axes()
    map_job = (x @ y)["mass.sum"]
    image = (x @ y)(sim)["mass.sum"].image
    blurred = image.psf(fwhm=1.0)
    assert image.data.shape == (3, 4)
    assert image.data[2, 1] == 6
    p = Gini()(PSF(fwhm=1.0)(map_job.image))
    assert isinstance(p, CalculatorBase)
    assert p.to_signature().hash == map_job.image.psf(fwhm=1.0).gini().to_signature().hash
    assert p(sim) == pytest.approx(blurred.gini())
    assert Times(3)(p)(sim) == pytest.approx(3 * blurred.gini())
    assert Times(2).apply(4.0) == 8
    assert Times(3)(p).to_signature().hash != Times(2)(p).to_signature().hash
    assert calculator_from_signature(p.to_signature())(sim) == pytest.approx(p(sim))
    with pytest.raises(TypeError):
        Times(3)(4.0)
    with pytest.raises(TypeError):
        Gini()(p.run(sim))
    out = Pipeline({"g": map_job.image.gini(), "m": map_job.image.m20()})(sim)
    assert out["g"] == pytest.approx(image.process.morphology.gini())
    assert out["m"] == pytest.approx(image.process.morphology.m20())


def test_field_archive_and_dimension(sim):
    x, y = axes()
    xy = Bin2D(x, y)
    np.testing.assert_equal(xy(sim).shape_bins, (4, 3))
    assert Bin3D(x, y, Bin1D("z", -1, 1, 2))(sim).shape_bins == (4, 3, 2)
    field = xy["mass.sum"](sim)
    stored = portable(field)
    assert stored.shape_bins == (4, 3)
    np.testing.assert_array_equal(stored.image.data, field.image.data)
    assert stored.image.gini() == field.image.gini()
    assert str(stored.units) == str(field.units)
    processed = portable(stored.image.psf(fwhm=0.4))
    assert processed.ops and processed.x_label == "x"
    assert processed.m20() == pytest.approx(field.image.psf(fwhm=0.4).m20())
    with pytest.raises(ValueError):
        x(sim)["mass.sum"].image
    with pytest.raises(ValueError):
        xy(sim)["mass.sum"].profile
    with pytest.raises(TypeError):
        x[0]


def test_profiles_and_plugins(sim):
    x, y = axes()
    curve = x(sim)["mass.sum"].profile
    fit = curve.fit(model="linear")
    assert float(fit.slope) == pytest.approx(9)
    assert float(portable(fit).intercept) == pytest.approx(1.5)
    assert float(x["mass.sum"].profile.fit(model="linear")(sim).slope) == pytest.approx(9)
    assert float(portable(curve).fit(model="linear").slope) == pytest.approx(9)

    @dataclass(frozen=True)
    class ValidPixels(ImagePost[int], name="measurement_valid_pixels", version=1):
        def process(self, image):
            return int(np.isfinite(image.data).sum())

    @dataclass(frozen=True)
    class FirstValue(ProfilePost[float], name="measurement_first_value", version=1):
        def process(self, curve: ProfileData):
            return float(curve.y[0])

    mass = (x @ y)["mass.sum"]
    assert "measurement_valid_pixels" in ImagePost.available()
    assert ValidPixels()(mass.image)(sim) == 12
    assert mass.image.post.measurement_valid_pixels()(sim) == 12
    assert mass(sim).image.post.measurement_valid_pixels() == 12
    assert FirstValue()(x["mass.sum"].profile)(sim) == 6
    assert curve.post.measurement_first_value() == 6
    with pytest.raises(ValueError, match="rxy"):
        x(sim).profile.bar()


def test_clumps_match_old(sim):
    from pynbodyext.properties import ImageClumps

    x, y = axes()
    xy = x @ y
    legacy = ImageClumps(source=xy, field="mass.sum", threshold="3 Msol")(sim)
    new = xy["mass.sum"].image.clumps(threshold="3 Msol")(sim)
    for name in ("labels", "count", "gini", "m20"):
        np.testing.assert_allclose(new[name], legacy[name], equal_nan=True)


def test_peak_bar_replay_and_saved_fields():
    from pynbodyext.properties import BarStructure, FourierModes

    sim = pynbody.new(star=16)
    phi = np.deg2rad(np.repeat([89, -89, -85, -60], 4) + np.tile([0, 90, 180, 270], 4))
    pos = np.c_[np.cos(phi), np.sin(phi), np.zeros(16)] * np.repeat([1, 2, 3, 4], 4)[:, None]
    sim["pos"] = SimArray(1000 * pos, "pc")
    sim["mass"] = SimArray(1 + np.repeat([0.4, 0.8, 0.5, 0.3], 4) * np.tile([1, -1, 1, -1], 4), "Msol")
    sim["vel"] = SimArray(-12 * np.c_[-pos[:, 1], pos[:, 0], pos[:, 2]], "km s^-1")
    rings = Bin1D("rxy", edges=[0, 1500, 2500, 3500, 4500, 5500])
    reference = BarStructure(source=FourierModes(rings, modes=(4, 2)))(sim)
    job = rings.profile.bar(pattern_speed=True)
    replay = CalculatorBase.from_key(job.signature_key)
    grid = rings(sim)
    direct = grid.profile.bar(pattern_speed=True)
    for result in (direct, portable(job(sim)), replay(sim), portable(grid).profile.bar(pattern_speed=True)):
        assert result.detected and result.method == "peak_ring"
        for key in ("mask", "length", "strength", "angle", "peak_radius"):
            np.testing.assert_allclose(result[key], reference[key])
        np.testing.assert_allclose(result.peak_pattern_speed, reference["pattern_speed"])
    assert grid.profile.bar().peak_pattern_speed is None
    with pytest.raises(KeyError, match="angle2"):
        portable(rings.with_active(["A2"])(sim)).profile.bar()


def test_real_store_preserves_products(sim):
    from pynbodyext.calculate import InMemoryResultStore

    store = InMemoryResultStore()
    x, y = axes()
    mass = (x @ y)["mass.sum"]
    for calc in (mass, mass.image, mass.image.psf(fwhm=0.5), x["mass.sum"].profile, x["mass.sum"].profile.fit()):
        first = calc(sim, store=store)
        again = calc.run(sim, store=store, reuse=True)
        assert again.from_store and type(again.value) is type(first)
    assert mass(sim, store=store, reuse=True).image.gini() == mass.image.gini()(sim)


def test_saved_definition_is_pinned(extension_registry, sim):
    from pynbodyext.calculate import derived, BinQuery

    @derived(version=4, requires=("count",))
    def count_test_pinned(grid):
        return grid["count"]

    x, _ = axes()
    saved = portable(x.with_active([count_test_pinned()])(sim))
    np.testing.assert_array_equal(saved[count_test_pinned()], 3)
    with pytest.raises(KeyError, match="version"):
        saved[BinQuery("count_test_pinned", 3)]


def test_unsafe_recipe_versions_and_dynamic_sources_are_rejected(sim):
    from pynbodyext.calculate.nodes.recipes import validate_recipe_types
    from pynbodyext.calculate.result.signature import CalculatorSignature

    x, y = axes()
    job = (x @ y)["mass.sum"].image.gini()
    payload = job.to_signature().as_dict()["payload"]
    payload["init"]["version"] = 42
    with pytest.raises(ValueError, match="version"):
        validate_recipe_types(CalculatorSignature(payload=payload))
    with pytest.raises(TypeError, match="static"):
        Times(factor=x)(job)
    with pytest.raises(TypeError):
        Times(factor=3).apply(job.run(sim))


def test_slots_registration_static_masks_and_bound_state(sim):
    @dataclass(frozen=True, slots=True)
    class NumberOfPixels(ImagePost[int], name="measurement_size", version=3):
        def process(self, image):
            return int(image.data.size)

    assert NumberOfPixels.version == 3
    assert ImagePost.available()["measurement_size"] is NumberOfPixels
    x, y = axes()
    plan = (x @ y)["mass.sum"].image
    mask = np.ones((3, 4), dtype=bool)
    p = plan.gini(mask=mask)
    key = p.signature_key
    expected = p(sim)
    mask[0, :] = False
    p.settings["mask"][1, :] = False
    assert p(sim) == expected == CalculatorBase.from_key(key)(sim)
    assert p.signature_key == key
    assert NumberOfPixels()(plan)(sim) == 12


def test_mask_orientation_survives_replay(sim):
    x, y = axes()
    axis = x @ y
    mass = axis(sim)["mass.sum"]
    mask = mass > 5
    expected = mass.image.gini(mask=mask)
    p = axis["mass.sum"].image.gini(mask=mask)
    assert p(sim) == expected
    assert CalculatorBase.from_key(p.signature_key)(sim) == expected


def test_projection_returns_detached_data(sim):
    x, y = axes()
    field = (x @ y)["mass.sum"](sim)
    assert not hasattr(field.bins, "sim")
    assert field.sim is None
    assert not field.image.data.flags.writeable
    assert not x.queries.describe("beta")["available"]


def test_physical_psf_and_saved_unit_conversion(sim):
    from pynbody import units

    x, y = axes()
    image = (x @ y)(sim)["mass.sum"].image
    width = units.Unit("500 pc")
    ref = image.psf(fwhm=0.5)
    np.testing.assert_allclose(portable(image.psf(fwhm=width)).data, ref.data)
    job = (x @ y)["mass.sum"].image.psf(fwhm=width)
    np.testing.assert_allclose(CalculatorBase.from_key(job.signature_key)(sim).data, ref.data)
    sim.properties.update(a=0.5, h=0.25)
    sim["mass"].units = "Msol h^-1"
    column = x["mass.sum"](sim)
    np.testing.assert_allclose(portable(column).in_units("Msol"), [24, 60, 96, 132])


def test_plugins_cannot_overwrite_source_data(sim):
    @dataclass(frozen=True)
    class MutateImage(ImagePost[int], name="measurement_mutable_probe", version=1):
        def process(self, image):
            image.data[0, 0] = -1
            return 1

    x, y = axes()
    grid = (x @ y)(sim)
    with pytest.raises(ValueError, match="read-only"):
        MutateImage().apply(grid["mass.sum"].image)
    assert grid["mass.sum"][0, 0] == 1


def test_multi_column_plugins_declare_measurements(sim):
    @dataclass(frozen=True)
    class MassPerParticle(
        ProfilePost[float], name="measurement_average", version=1, requires=("mass.sum", "count"), axis="x"
    ):
        def process(self, profile):
            return float(np.sum(profile.columns["mass.sum"]) / np.sum(profile.columns["count"]))

    x, y = axes()
    expected = 6.5
    assert x(sim).profile.post.measurement_average() == expected
    job = x.profile.post.measurement_average()
    assert CalculatorBase.from_key(job.signature_key)(sim) == expected
    assert x.profile.apply(MassPerParticle())(sim) == expected
    assert "measurement_average" not in dir(y(sim).profile.post)
    with pytest.raises(ValueError, match="axis"):
        y.profile.apply(MassPerParticle())


def test_smoothing_and_seeded_noise_replay(sim):
    x, y = axes()
    source = (x @ y)["mass.sum"].image
    plan = source.smooth(sigma=0.4).noise(sigma=0.1, seed=42)
    expected = source(sim).process.smooth.gaussian(sigma=0.4).process.noise.gaussian(sigma=0.1, rng=42)
    np.testing.assert_allclose(portable(plan(sim)).data, expected.data)
    np.testing.assert_allclose(CalculatorBase.from_key(plan.signature_key)(sim).data, expected.data)
    np.testing.assert_allclose(source(sim).smooth(sigma=0.4).noise(sigma=0.1, seed=42).data, expected.data)
    with pytest.raises(ValueError, match="seed"):
        source.noise(sigma=0.1, seed=None)
