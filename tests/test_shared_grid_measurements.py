"""One measurement per live grid and physical configuration, with isolated outputs."""

import sys
from collections import Counter

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.bins._measurements import _abundance, _bars, _dynamics, _halo, _lensing, _spin
from pynbodyext.properties import (
    AbundanceProfile,
    FourierModes,
    LensingProfile,
    RotationCurve,
    SpinProfile,
    ToomreQ,
    VelocityAnisotropy,
)
from pynbodyext.transforms import ShiftPosTo


@pytest.fixture
def stars():
    s = pynbody.new(star=4)
    s["pos"].units, s["vel"].units, s["mass"].units = "kpc", "km s^-1", "Msol"
    s["x"][:] = [0.2, 0.5, 1.4, 1.5]
    s["vy"][:] = [1, -1, 3, 4]
    s["vx"][:] = [0, 1, 2, 3]
    s["mass"][:] = [1, 3, 2, 4]
    s["O"] = np.full(4, 0.01)
    s["H"] = np.full(4, 0.7)
    s["SN"] = np.full(4, 0.004)
    return s


@pytest.fixture
def tracked():
    previous = sys.getprofile()

    def start(*pairs):
        functions = {getattr(module, name).__code__ for module, name in pairs}
        calls = Counter()

        def count(frame, event, arg):
            if event == "call" and frame.f_code in functions:
                calls[frame.f_code] += 1

        sys.setprofile(count)
        return calls

    try:
        yield start
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize("property_first", [True, False])
@pytest.mark.parametrize("kind", ["spin", "rotation", "fourier", "anisotropy", "lensing", "abundance"])
def test_equivalent_queries_and_calculators_share_measurements(stars, tracked, kind, property_first):
    plan = Bin1D("r" if kind == "anisotropy" else "rxy", edges=[0, 1, 2])
    q = plan.queries
    cases = {
        "spin": (_spin, "measure", lambda b: SpinProfile([0, 0, 2], bins=b), q.spin().mass, "mass"),
        "rotation": (_dynamics, "rotation_curve", RotationCurve, "v_circ", "v_circ"),
        "fourier": (
            _bars,
            "fourier_modes",
            lambda b: FourierModes(b, modes=(2,), pattern_speed=False),
            "A2",
            "amplitude",
        ),
        "anisotropy": (_dynamics, "velocity_anisotropy", VelocityAnisotropy, "beta", "beta"),
        "lensing": (_lensing, "measure", lambda b: LensingProfile(b, 10), q.lensing(10).kappa, "kappa"),
        "abundance": (
            _abundance,
            "measure",
            lambda b: AbundanceProfile("O", "H", bins=b),
            q.abundance("O", "H").weight,
            "weight",
        ),
    }
    module, name, build, key, column = cases[kind]
    calls = tracked((module, name))
    grid = plan(stars)
    if property_first:
        data = build(grid)(stars)
        expected = data[column].copy().reshape(-1)
        data[column][:] = -1
        field = grid[key]
    else:
        measured = grid[key]
        expected = measured.copy()
        measured[:] = -1
        field = build(grid)(stars)[column].reshape(-1)
    np.testing.assert_allclose(field, expected)
    assert sum(calls.values()) == 1


def test_spin_eager_pipeline_uses_the_same_measurement(stars, tracked):
    plan = Bin1D("rxy", edges=[0, 1, 2])
    q = plan.queries.spin()
    shared = plan.with_active([q.angle_deg, q.retrograde_fraction])
    calls = tracked((_spin, "measure"))
    out = Pipeline({"tilt": shared[q.angle_deg], "spin": SpinProfile([0, 0, 1], bins=shared)})(stars)
    np.testing.assert_allclose(out["tilt"], out["spin"]["angle_deg"])
    assert sum(calls.values()) == 1


@pytest.mark.parametrize("warm", [True, False])
def test_live_grid_rejects_temporary_frame_before_group_lookup(stars, warm):
    plan = Bin1D("rxy", edges=[0, 3])
    grid = plan(stars)
    key = plan.queries.spin().retrograde_fraction
    if warm:
        np.testing.assert_allclose(grid[key], [0.3])
    shift = ShiftPosTo(np.array([2.0, 0.0, 0.0]))
    job = SpinProfile([0, 0, 1], bins=grid).transform(shift)
    with pytest.raises(ValueError, match="frame"):
        Pipeline({"spin": job})(stars)
    assert stars.current_transformation() is None
    np.testing.assert_allclose(grid[key], [0.3])


def test_pipeline_eager_frame_survives_reversion_without_rereading_particles(stars):
    plan = Bin1D("rxy", edges=[0, 3])
    key = plan.queries.spin().retrograde_fraction
    job = plan.with_active([key]).transform(ShiftPosTo(np.array([2.0, 0.0, 0.0])))
    data = Pipeline({"grid": job})(stars)
    assert stars.current_transformation() is None
    np.testing.assert_allclose(data["grid"][key], [0.7])
    with pytest.raises(ValueError, match="frame"):
        data["grid"]["A2"]
    with pytest.raises(ValueError, match="frame"):
        data["grid"]["x.sum"]
    with pytest.raises(ValueError, match="frame"):
        data["grid"].queries.apply(len)
    with pytest.raises(ValueError, match="frame"):
        _ = data["grid"].star
    np.testing.assert_array_equal(data["grid"]["count"], [4])


def test_different_spin_components_and_references_are_separate(stars, tracked):
    plan = Bin1D("rxy", edges=[0, 1, 2])
    grid = plan(stars)
    calls = tracked((_spin, "measure"))
    np.testing.assert_allclose(grid[grid.queries.spin().retrograde_fraction], [0.75, 0])
    other = SpinProfile([0, 0, -1], bins=grid)(stars)
    np.testing.assert_allclose(other["retrograde_fraction"], [0.25, 1])
    subset = SpinProfile([0, 0, 1], bins=grid, component=[True, False, False, True])(stars)
    np.testing.assert_allclose(subset["retrograde_fraction"], [0, 0])
    assert sum(calls.values()) == 3
    with pytest.raises(ValueError, match="same particle view"):
        SpinProfile([0, 0, 1], bins=grid)(stars[:2])


def test_abundance_metadata_and_nested_source_arrays_are_private(stars):
    grid = Bin1D("rxy", edges=[0, 1, 2])(stars)
    options = {"source_fields": ("SN",)}
    data = AbundanceProfile("O", "H", bins=grid, **options)(stars)
    data["source_mass"]["SN"][:] = 0
    data["profile_definition"]["weight_field"] = "corrupted"
    column = grid[grid.queries.abundance("O", "H", **options).source_mass["SN"]]
    np.testing.assert_allclose(column, [0.016, 0.024])
    assert column.provenance["profile_definition"]["weight_field"] == "mass"


def test_toomre_shares_default_gravity_but_not_external_curve(stars, tracked):
    plan = Bin1D("rxy", edges=[0, 1, 2])
    calls = tracked((_dynamics, "_curve"), (_dynamics, "tracer_moments"))
    grid = plan(stars)
    expected = grid["toomre_q_star"]
    direct = ToomreQ(grid)(stars)
    np.testing.assert_allclose(direct["Q"], expected)
    external = ToomreQ(grid, rotation_curve=(100, 101))(stars)
    np.testing.assert_allclose(external["v_circ"], [100, 101])
    assert sorted(calls.values()) == [1, 1]


@pytest.fixture
def gas():
    s = pynbody.new(gas=3)
    s["pos"].units, s["mass"].units = "kpc", "Msol"
    s["x"][:] = [0.25, 1.0, 2]
    s["mass"][:] = [1, 3, 10]
    s["temp"] = SimArray([1e4, 1e5, 1e6], "K")
    return s


def test_cgm_uses_only_requested_inputs_and_shares_phase_labels(gas, tracked):
    plan = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    q = plan.queries.cgm(temperature_cuts=(1e5,), cooling_time_field="tcool")
    cold, hot = q.phases
    calls = tracked((_halo, "shell_radii"))
    grid = plan(gas)
    np.testing.assert_array_equal(grid[cold.count], [1, 0])
    np.testing.assert_allclose(grid[hot.mass].in_units("Msol"), [0, 3])
    np.testing.assert_allclose(grid[hot.mass_fraction], [0, 1])
    np.testing.assert_allclose(grid[hot.temperature].in_units("K"), [np.nan, 1e5])
    assert "rho" not in plan.queries.describe(hot.mass)["particles"]
    with pytest.raises(KeyError, match="rho"):
        _ = grid[hot.volume]
    with pytest.raises(KeyError, match="ne"):
        _ = grid[hot.entropy]
    gas["ne"] = SimArray([1.0, 2, 3], "cm^-3")
    assert np.isfinite(grid[hot.entropy][1])
    gas["tcool"] = SimArray([1.0, 2, 3], "Gyr")
    np.testing.assert_allclose(grid[hot.cooling_time], [np.nan, 2])
    gas["rho"] = SimArray([1.0, 1, 1], "Msol kpc^-3")
    np.testing.assert_allclose(grid[cold.volume].in_units("kpc^3"), [1, 0])
    with pytest.raises(KeyError, match="nH"):
        _ = grid[cold.emission_measure]
    assert sum(calls.values()) == 1
    saved = CalculatorBase.from_key(plan.select(hot.mass, cold.count).signature_key)(gas)
    np.testing.assert_array_equal(saved[cold.count], [1, 0])


def test_cgm_unphased_count_and_mass_need_no_thermal_fields(gas):
    del gas["temp"]
    plan = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    q = plan.queries.cgm().phases[0]
    grid = plan(gas)
    np.testing.assert_array_equal(grid[q.count], [1, 1])
    np.testing.assert_allclose(grid[q.mass], [1, 3])
    with pytest.raises(KeyError, match="temp"):
        _ = grid[q.temperature]
