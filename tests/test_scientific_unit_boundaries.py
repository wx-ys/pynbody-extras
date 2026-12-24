"""Measurements preserve physical scales at field and bin boundaries."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.properties import KappaRot, KappaRotMean, SurfaceDensity


@pytest.fixture
def stars():
    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[1.0, 0, 0], [-2.0, 0, 0], [0, 3.0, 0]], "kpc")
    sim["vel"] = SimArray([[0, 1.0, 0], [0, -1.0, 0], [1.0, 0, 1.0]], "km s^-1")
    sim["mass"] = SimArray([1.0, 1.0, 2.0], "Msol")
    return sim


@pytest.mark.parametrize(("job", "expected"), [(KappaRot(), 2 / 3), (KappaRotMean(), 5 / 6)])
@pytest.mark.parametrize(("field", "unit"), [("ke", "m^2 s^-2"), ("vcxy", "m s^-1")])
def test_rotational_support_is_dimensionless(stars, job, expected, field, unit):
    assert job(stars) == pytest.approx(expected)
    stars[field].convert_units(unit)
    assert job(stars) == pytest.approx(expected)
    assert stars[field].units == pynbody.units.Unit(unit)


def test_surface_density_uses_position_units_for_bare_apertures_and_area(stars):
    stars["rxy"].convert_units("pc")
    for job in (SurfaceDensity(3, 1), SurfaceDensity("3000 pc", "1 kpc")):
        # Strict boundaries exclude the first and last star.
        assert float(job(stars).in_units("Msol kpc^-2")) == pytest.approx(1 / (8 * np.pi))
    assert stars["rxy"].units == pynbody.units.Unit("pc")


@pytest.mark.parametrize("aperture", [(1, 3), (1, -1), (2, 2), (np.inf, 0)])
def test_surface_density_requires_a_positive_finite_annular_area(stars, aperture):
    with pytest.raises(ValueError, match="rmin"):
        SurfaceDensity(*aperture)(stars)


@pytest.mark.parametrize("job", [KappaRot(), KappaRotMean(), SurfaceDensity(3)])
def test_corrected_measurements_have_new_replayable_signatures(job):
    assert job.to_signature().payload["version"] == 1
    assert CalculatorBase.from_key(job.signature_key).signature_key == job.signature_key


@pytest.mark.parametrize("axis", ["r", "rxy", "x", lambda sim: sim["rxy"]])
@pytest.mark.parametrize(
    "bounds",
    [
        {"edges": SimArray([0.0, 1500.0], "pc")},
        {"lows": SimArray([500.0], "pc"), "highs": [2.0]},
        {"lows": [0.0], "highs": SimArray([1500.0], "pc")},
        {"edges": [0.0, SimArray(1500.0, "pc")]},
        {"edges": lambda sim: SimArray([0.0, 1500.0], "pc")},
    ],
)
def test_explicit_bounds_reject_foreign_units_before_assignment(stars, axis, bounds):
    with pytest.raises(ValueError, match="units"):
        Bin1D(axis, **bounds)(stars)


def test_explicit_bounds_match_native_field_and_generated_bounds_convert(stars):
    stars["rxy"].convert_units("pc")
    for axis in (
        Bin1D("rxy", edges=SimArray([0, 1500], "pc")),
        Bin1D("rxy", lows=[0], highs=SimArray([1500], "pc")),
        Bin1D("rxy", 0, "1.5 kpc", 1),
    ):
        np.testing.assert_array_equal(axis(stars)["count"], [1])


def test_nonspatial_field_cannot_accept_explicit_length_or_discard_it(stars):
    with pytest.raises(ValueError, match="units"):
        Bin1D("mass", edges=SimArray([0, 2], "kpc"))(stars)
    with pytest.raises(ValueError, match="units"):
        Bin1D(lambda sim: np.asarray(sim["mass"]), edges=SimArray([0, 2], "Msol"))(stars)


def test_explicit_metadata_must_match_a_labelled_field(stars):
    with pytest.raises(ValueError, match="units"):
        Bin1D("r", edges=[0, 1500], units="pc")(stars)
    assert Bin1D("r", edges=[0, 1.5], units="kpc")(stars)["count"][0] == 1


def test_object_array_of_scalar_quantities_keeps_unit_checks(stars):
    edges = np.empty(2, dtype=object)
    edges[:] = [0.0, SimArray(1500.0, "pc")]
    with pytest.raises(ValueError, match="units"):
        Bin1D("r", edges=edges)(stars)


@pytest.mark.parametrize("dynamic", [False, True])
def test_mask_wrapped_bin_edges_keep_units_and_never_use_hidden_values(stars, dynamic):
    def boundary(value):
        return (lambda sim: value) if dynamic else value

    other = Bin1D("y", edges=[-4, 4])
    foreign = np.ma.array(SimArray([0.0, 1500.0], "pc"), mask=False)
    with pytest.raises(ValueError, match="units"):
        (Bin1D("r", edges=boundary(foreign)) @ other)(stars)
    hidden = np.ma.array([0.0, 1.5], mask=[False, True])
    with pytest.raises(ValueError, match="masked"):
        (Bin1D("r", edges=boundary(hidden)) @ other)(stars)
    with pytest.raises(ValueError, match="masked"):
        Bin1D("r", lows=[0], highs=boundary([np.ma.masked]))(stars)


def test_boundary_masks_are_resolved_before_recipe_lookup(stars):
    values = SimArray([0.0, 1.5], "kpc")
    wrapped = np.ma.array(values, mask=False)
    key = Bin1D("r", edges=wrapped).signature_key
    assert key == Bin1D("r", edges=values).signature_key
    assert CalculatorBase.from_key(key)(stars)["count"][0] == 1
    wrapped.mask[1] = True
    with pytest.raises(ValueError, match="masked"):
        Bin1D("r", edges=wrapped)
    with pytest.raises(ValueError, match="masked"):
        Bin1D("r", 0, np.ma.masked, 1)


def test_custom_bin_algorithm_preserves_boundary_checks(stars):
    with pytest.raises(ValueError, match="masked"):
        Bin1D("r", 0, 4, 1, mode=lambda *args: np.ma.array([0.0, 4.0], mask=[False, True]))(stars)
    with pytest.raises(ValueError, match="units"):
        Bin1D("r", 0, 4, 1, mode=lambda *args: np.ma.array(SimArray([0.0, 1500.0], "pc")))(stars)
