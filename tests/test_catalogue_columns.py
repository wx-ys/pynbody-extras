"""Column handling shared by offline catalogue measurements."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pynbody
import pytest
from import_graph import runtime_importers
from pynbody.array import SimArray

from pynbodyext import properties
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.properties import (
    conditional_percentiles,
    mass_function,
    match_controls,
    neighbour_environment,
    star_forming_sequence,
    stratified_sample,
)


def test_catalogue_measurements_do_not_import_each_other_for_column_handling():
    root = Path(properties.__file__).parents[1]
    imports = runtime_importers(root, package_root=root.parent)
    names = {"matching", "membership", "clustering", "neighbours", "crossmatch", "population"}
    modules = {f"pynbodyext.analysis.catalogues.{name}" for name in names}
    modules.add("pynbodyext.analysis.histories.events")
    assert modules | {"pynbodyext.kernels.catalogue_groups", "pynbodyext.kernels.catalogue"} <= imports.keys()
    dependencies = {
        (source, target)
        for source in modules | {"pynbodyext.kernels.catalogue_groups", "pynbodyext.kernels.catalogue"}
        for target in imports.get(source, ())
        if target in modules
    }
    assert not dependencies
    for module in ("pynbodyext.extensions.postprocessors.absorption", "pynbodyext.analysis.line_profiles"):
        assert "pynbodyext.extensions.properties._gas" not in imports[module]


def test_catalogue_cut_converts_before_comparison_and_rejects_missing_or_unitless_targets():
    from pynbodyext.kernels.catalogue import _column_number

    mass = SimArray([1.0], "kg")
    cut = SimArray(np.float32(1e10), "Msol")
    with np.errstate(over="raise"):
        assert _column_number(cut, mass, "mass") == pytest.approx(1e10 * pynbody.units.Msol.ratio("kg"))
    for invalid in (np.ma.masked, np.inf, [2.0], True, "1 kpc"):
        with pytest.raises(ValueError):
            _column_number(invalid, mass, "mass")
    with pytest.raises(ValueError, match="unitless"):
        _column_number(cut, np.ones(1), "mass")


def test_conditional_percentiles_count_each_population_once():
    with patch.object(np, "bincount", wraps=np.bincount) as count:
        sample = conditional_percentiles([2, 1, 0, -1], [np.nan, 3, 5, 7], [0, 1, 2])
        np.testing.assert_array_equal(sample.population, [1, 2])
        np.testing.assert_array_equal(sample.counts, [1, 1])
        assert count.call_count == 1


def test_weighted_mass_function_counts_each_population_once():
    with patch.object(np, "bincount", wraps=np.bincount) as count:
        mass = mass_function([10, 1, 100, 0], [0, 1, 2], volume_mpc3=1, weights=[2, 3, 4, 5])
        np.testing.assert_array_equal(mass.counts, [1, 2])
        np.testing.assert_array_equal(mass.density, [3, 6])
        assert count.call_count == 1


def test_sequence_reuses_mass_bins_for_reference_and_full_sample():
    with patch.object(SampleAxis, "assign", autospec=True, side_effect=SampleAxis.assign) as assign:
        sequence = star_forming_sequence([1, 10, 100, 10, 0], [1, 10, 1, 0, 1], [0, 1, 2])
    np.testing.assert_array_equal(sequence.log_ssfr, [0, -1])
    np.testing.assert_array_equal(sequence.reference_counts, [1, 2])
    np.testing.assert_array_equal(sequence.counts, [1, 3])
    assert assign.call_count == 1


def test_sampling_converts_read_only_edges_in_column_context_and_keeps_seeded_rows():
    sim = pynbody.new(dm=9)
    sim.properties.update(a=0.25, h=0.5)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [3, 0.5, 2, 4, 1, np.nan, 1.5, -1, 3.5]
    x = sim["x"]
    edges = SimArray([0.0, 1.0, 2.0], "kpc")
    edges.flags.writeable = x.flags.writeable = False
    with patch.object(np.ma, "getmaskarray", wraps=np.ma.getmaskarray) as getmask:
        sample = stratified_sample(x, edges, per_bin=2, seed=7)
    np.testing.assert_array_equal(sample.population, [3, 4])
    np.testing.assert_array_equal(sample.indices, [4, 6, 3, 8])
    np.testing.assert_array_equal(edges, [0, 1, 2])
    assert not any(call.args[0] is x or call.args[0] is edges for call in getmask.call_args_list)


def test_result_edges_are_writable_and_detached_from_read_only_input():
    edges = np.arange(0.0, 5.0)[::2]
    edges.flags.writeable = False
    y = np.ma.array([5, 6, 7], mask=[True, False, False])
    sample = conditional_percentiles([0, 2, 4], y, edges, percentiles=[50])
    np.testing.assert_equal(sample.values, [[np.nan, 6.5]])
    assert not np.shares_memory(edges, sample.edges)
    sample.edges[1] = 3
    np.testing.assert_array_equal(edges, [0, 2, 4])


def test_matching_and_neighbours_skip_dummy_masks_and_wrap_a_private_copy():
    positions = np.array([[-1.0, 0, 0], [0, 0, 0]])
    masses = np.array([1.0, 2.0])
    labels = np.array(["a", "a"])
    positions.flags.writeable = masses.flags.writeable = False
    with patch.object(np.ma, "getmaskarray", wraps=np.ma.getmaskarray) as getmask:
        neighbours = neighbour_environment(positions, masses, boxsize=10, radius=2, orders=[1])
        pairs = match_controls({"m": masses, "group": labels}, [0], [1], scales={"m": 1}, exact=["group"])
    np.testing.assert_array_equal(neighbours.distances[1], [1, 1])
    assert positions[0, 0] == -1
    assert pairs[0].control == 1
    assert not any(call.args[0] is value for call in getmask.call_args_list for value in (positions, masses, labels))
