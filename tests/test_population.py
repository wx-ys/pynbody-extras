"""Population estimates with independently counted denominators and saved measurements."""

import math

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import ParamSum
from pynbodyext.properties.population import (
    conditional_percentiles,
    mass_function,
    stack_profiles,
    star_forming_sequence,
)


def test_mass_function_uses_comoving_volume_actual_dex_widths_and_sampling_weights():
    m = SimArray(np.array([1, 2, 10, 1000, 0, np.nan, 0.1], dtype=np.float32), "1e8 Msol")
    result = mass_function(m, [8, 9, 11, 12], volume_mpc3=SimArray(2e9, "kpc^3"), weights=[1, 2, 4, 5, 1, 1, 1])
    np.testing.assert_array_equal(result.counts, [2, 1, 1])
    np.testing.assert_allclose(result.density.in_units("Mpc^-3"), [1.5, 1, 2.5], rtol=2e-14)
    assert result.outside == 1 and result.missing == 1 and result.zero_mass == 1
    assert np.dot(result.density, np.diff(result.log_edges)) * 2 == pytest.approx(12)
    empty = mass_function([], [8, 9], volume_mpc3=1)
    np.testing.assert_array_equal(empty.density, [0])


def test_counts_use_float64_and_the_final_edge_is_inclusive():
    # The small weights together move a float64 sum, individually they would be rounded away.
    w = np.array([1e16] + [1.0] * 257)
    result = mass_function(np.full(len(w), 1e9), [8, 9], volume_mpc3=1, weights=w)
    assert float(result.density[0]) == math.fsum(w)
    assert result.counts[0] == len(w)


def test_ordinary_percentiles_interpolate_extreme_finite_values_without_overflow():
    from pynbodyext.calculate.bins.statistics import Percentile

    y = np.array([-1e308, 1e308])
    profiles = [{"radial_edges": [0, 1], "q": [v]} for v in y]
    with np.errstate(over="raise", invalid="raise"):
        assert Percentile("p25", 25)(y, None) == pytest.approx(-5e307)
        for result in (conditional_percentiles([0, 0], y, [0, 1], percentiles=[25, 50, 75]),
                       stack_profiles(profiles, "q", percentiles=[25, 50, 75])):
            np.testing.assert_allclose(result.values[:, 0], [-5e307, 0, 5e307])


def test_conditional_percentiles_keep_empty_bins_real_zeros_and_physical_units():
    x = SimArray([0, 5, 10, 10, 30, 31], "kpc")
    y = np.ma.array([0, 8, 1e9, 4, np.nan, 9], mask=[0, 0, 1, 0, 0, 0], dtype=float)
    y.units = pynbody.units.Unit("km s^-1")
    result = conditional_percentiles(x, y, SimArray([0, 1, 2, 3], "10 kpc"), percentiles=[25, 50])
    np.testing.assert_array_equal(result.population, [2, 2, 1])
    np.testing.assert_array_equal(result.counts, [2, 1, 0])
    np.testing.assert_allclose(result.edges.in_units("pc"), [0, 10000, 20000, 30000])
    np.testing.assert_allclose(result.values.in_units("m s^-1"), [[2000, 4000, np.nan], [4000, 4000, np.nan]])
    assert y.mask.tolist() == [False, False, True, False, False, False]


def test_sequence_calibrates_on_a_separate_selection_and_never_treats_missing_as_zero():
    m = SimArray([1, 1, 1, 1, 1, 1, 10, 100], "1e9 Msol")
    sfr = np.ma.array([100, 10000, 100, 1, 0, 0, 0, 10], mask=[0, 0, 0, 0, 0, 1, 0, 0])
    sfr.units = pynbody.units.Unit("1e-3 Msol yr^-1")
    ref = np.array([True, True] + [False] * 6)
    result = star_forming_sequence(m, sfr, [9, 10, 11], reference=ref, min_count=2)
    np.testing.assert_allclose(result.log_ssfr, [-9, np.nan])
    np.testing.assert_allclose(result.offset_dex, [-1, 1, -1, -3, -np.inf, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(result.reference_counts, [2, 0])
    np.testing.assert_array_equal(result.counts, [5, 0])
    np.testing.assert_array_equal(result.quenched, [2, 0])
    np.testing.assert_allclose(result.quenched_fraction, [2 / 5, np.nan])


def test_sequence_works_in_log_space_even_when_the_linear_ratio_underflows():
    result = star_forming_sequence([1e240, 1e240], [1e-210, 1e-212], [239, 241])
    np.testing.assert_allclose(result.log_ssfr, [-451])
    np.testing.assert_allclose(result.offset_dex, [1, -1])


def test_temperature_phases_and_individual_radius_scales_survive_stacking():
    a = {
        "radial_edges": SimArray([0, 5, 10], "kpc"),
        "temperature_cuts": SimArray([1e5], "K"),
        "mass": SimArray([[0, 4], [8, np.nan]], "Msol"),
    }
    b = {
        "radial_edges": SimArray([0, 10000, 20000], "pc"),
        "temperature_cuts": SimArray([10], "1e4 K"),
        "mass": SimArray([[1, 2], [np.nan, np.nan]], "2 Msol"),
    }
    stack = stack_profiles([a, None, b], "mass", scales_kpc=[10, 12, 20], percentiles=[50])
    np.testing.assert_allclose(stack.edges, [0, 0.5, 1])
    np.testing.assert_array_equal(stack.counts, [[2, 2], [1, 0]])
    np.testing.assert_allclose(stack.values.in_units("Msol")[0], [[1, 4], [8, np.nan]])
    np.testing.assert_array_equal(stack.temperature_cuts.in_units("K"), [1e5])
    assert stack.population == 3
    with pytest.raises(ValueError, match="grid"):
        stack_profiles([a, b], "mass")
    with pytest.raises(ValueError, match="phase"):
        stack_profiles([a, {**a, "temperature_cuts": [1e4]}], "mass")
    with pytest.raises(ValueError, match="units"):
        stack_profiles([a, {**a, "mass": np.ones((2, 2))}], "mass")


def test_mass_binned_stacks_include_all_eligible_rows_in_population():
    items = [
        {"radial_edges": [0, 1, 2], "q": [1, 2]},
        {"radial_edges": [0, 1, 2], "q": [5, np.nan]},
        None,
        {"radial_edges": [0, 1, 2], "q": [0, 3]},
        {"radial_edges": [0, 1, 2], "q": [10, 12]},
    ]
    result = stack_profiles(items, "q", mass=[1e9, 1e9, 1e9, 1e12, np.nan], log_edges=[9, 10, 11, 12], percentiles=[50])
    np.testing.assert_array_equal(result.mass_counts, [3, 0, 1])
    np.testing.assert_array_equal(result.log_edges, [9, 10, 11, 12])
    assert result.population == 5
    np.testing.assert_array_equal(result.counts, [[2, 1], [0, 0], [1, 1]])
    np.testing.assert_allclose(result.values[0], [[3, 2], [np.nan, np.nan], [0, 3]])
    with pytest.raises(ValueError, match="mass"):
        stack_profiles(items, "q", mass=[1], log_edges=[9, 10])


def test_coarsening_conserves_totals_and_reconstructs_weighted_means_before_stacking():
    a = {"radial_edges": [0, 1, 2, 4], "mass": SimArray([1, 3, 0], "Msol"), "temp": SimArray([1, 5, np.nan], "K")}
    b = {"radial_edges": [0, 4, 6, 8], "mass": SimArray([2, 0, 1], "2 Msol"), "temp": SimArray([1, np.nan, 2], "10 K")}
    opts = {"coarsen_to": [0, 0.5, 1], "scales_kpc": [4, 8], "percentiles": [50]}
    totals = stack_profiles([a, b], "mass", **opts)
    np.testing.assert_allclose(totals.values.in_units("Msol"), [[4, 1]])
    means = stack_profiles([a, b], "temp", weight_field="mass", **opts)
    np.testing.assert_allclose(means.values.in_units("K"), [[7, 20]])
    np.testing.assert_array_equal(means.counts, [2, 1])
    with pytest.raises(ValueError, match="boundaries"):
        stack_profiles([a], "mass", coarsen_to=[0, 1.5, 4])
    with pytest.raises(ValueError, match="weight"):
        stack_profiles([a], "temp", weight_field="mass")


def test_detached_study_keeps_missing_rows_and_exact_refs(tmp_path):
    bins = Bin1D("r", edges=[0, 6, 20]).with_active(["mass.sum"])
    with Database(tmp_path / "db") as db:
        roots = [
            db.register(write_snapshot(tmp_path / f"snap_{i}"), simulation="box", snapshot=str(i)) for i in range(3)
        ]
        calculations = {"profile": bins, "M": ParamSum("mass")}
        db.study(objects=roots[:2], calculations=calculations).run()
        db.study(objects=roots, calculations=calculations).collect(missing="keep").save(tmp_path / "sample.json")
    table = StudyTable.load(tmp_path / "sample.json")
    result = stack_profiles(table, "mass.sum", label="profile")
    np.testing.assert_allclose(result.values.in_units("Msol")[1], [1, 9])
    np.testing.assert_array_equal(result.counts, [2, 2])
    np.testing.assert_allclose(result.edges.in_units("pc"), [0, 6000, 20000])
    assert result.population == 3
    assert result.refs == tuple(row.cell("profile").ref for row in table)
    assert result.refs[-1] is None and result.refs[0] is not None
    grouped = stack_profiles(table, "mass.sum", label="profile", mass="M", log_edges=[0, 2])
    assert grouped.mass_counts.tolist() == [2] and grouped.refs == result.refs
    np.testing.assert_allclose(grouped.values[:, 0], result.values)
    mass = mass_function(table.column("M"), [0, 2], volume_mpc3=2)
    assert mass.missing == 1 and mass.zero_mass == 0
    np.testing.assert_allclose(mass.density, [0.5])


def test_gadget_halo_mass_function_recovers_direct_number_counts(subfind):
    masses = subfind.halos().get_properties_all_halos()["Mass"].in_units("Msol")
    edges = np.arange(6, 17, 0.25)
    result = mass_function(masses, edges, volume_mpc3=1000.0)
    expected = np.histogram(np.log10(np.asarray(masses)), edges)[0]
    np.testing.assert_array_equal(result.counts, expected)
    assert np.sum(result.counts) == len(masses)
    assert np.dot(result.density, np.diff(edges)) * 1000 == pytest.approx(len(masses))


@pytest.mark.parametrize(
    "call",
    [
        lambda: mass_function([-1], [0, 1], volume_mpc3=1),
        lambda: mass_function([1], [0, 1], volume_mpc3=0),
        lambda: mass_function([1], [0, 1], volume_mpc3=np.ma.array(4, mask=True)),
        lambda: mass_function([1], [0, 1], volume_mpc3=1, weights=[-1]),
        lambda: mass_function([1], [0, 1], volume_mpc3=1, weights=[np.nan]),
        lambda: conditional_percentiles([1, 2], [3], [0, 1]),
        lambda: conditional_percentiles([1], [3], [0, 0]),
        lambda: conditional_percentiles([1], [3], [0, 1], percentiles=[-1]),
        lambda: star_forming_sequence([1], [-1], [0, 1]),
        lambda: star_forming_sequence([1], [1], [0, 1], reference=[1]),
        lambda: star_forming_sequence([1], [1], [0, 1], min_count=0),
        lambda: stack_profiles([None], "mass"),
        lambda: stack_profiles([{"radial_edges": [0, 1, 2], "mass": [1]}], "mass"),
        lambda: stack_profiles([{"radial_edges": [0, 1], "mass": [1]}], "mass", scales_kpc=[0]),
    ],
)
def test_invalid_scientific_inputs(call):
    with pytest.raises(ValueError):
        call()
