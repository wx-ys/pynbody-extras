"""Conservative particle deposition is distinct from a membership sum."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.extensions.bin_derived.deposition import DepositQueries
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import ParticleDeposit


@pytest.fixture
def gas():
    g = pynbody.new(gas=4)
    g["pos"] = SimArray([[0.5, 0.5, 0.5], [1, 1, 1], [2, 2, 2], [-1, 1.5, 1.5]], "kpc")
    g["mass"] = SimArray([1, 8, 3, 4], "Msol")
    g["temp"] = SimArray([100, 200, 300, 400], "K")
    g["smooth"] = SimArray([800, 1500, 1, 1200], "pc")
    return g


def axis(name):
    return Bin1D(name, edges=[0, 1, 2])


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
@pytest.mark.parametrize("periodic", [False, True])
def test_deposited_mass_and_density_preserve_boundaries_and_units(gas, method, periodic):
    cube = axis("z") @ axis("x") @ axis("y")
    params = {"method": method, "periodic": periodic}
    expected = ParticleDeposit(cube, **params)(gas)
    q = cube.queries.deposit(**params)
    assert isinstance(q, DepositQueries)
    grid = cube(gas)
    assert q == grid.queries.deposit(**params)
    assert grid[q.values].sum() == pytest.approx(16 if periodic else 12)
    for key in ("values", "density", "cell_measure"):
        query = getattr(q, key)
        recipe = cube[query]
        replay = CalculatorBase.from_key(recipe.signature_key)
        for actual in (grid[query], replay(gas)):
            np.testing.assert_allclose(actual.in_units(expected[key].units), expected[key])
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(grid.select(q.values, q.density)))
    np.testing.assert_allclose(saved[q.density], expected["density"])
    with pytest.raises(ValueError, match="weight"):
        _ = q.weight


def test_cic_differs_from_sum_and_columns_share_one_kernel(gas, monkeypatch):
    from pynbodyext.calculate.bins._measurements import _deposition

    calls = []
    original = _deposition._accumulate

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_deposition, "_accumulate", counting)
    grid = axis("x")(gas)
    q = grid.queries.deposit()
    np.testing.assert_allclose(grid["mass.sum"], [1, 11])
    np.testing.assert_allclose(grid[q.values], [5, 7])
    np.testing.assert_allclose(grid["deposit_density"], [5, 7])
    assert len(calls) == 1
    q = grid.queries.deposit("temp", weight_field="mass")
    np.testing.assert_allclose(grid[q.weight], [5, 7])
    np.testing.assert_allclose(grid[q.values], [180, 1700 / 7])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="density"):
        _ = q.density


def test_declared_coordinates_match_all_permutations_of_distinct_spatial_axes(gas):
    xy = axis("y") @ axis("x")
    q = xy.queries.deposit(method="sph")
    assert len(xy.queries.describe(q.values)["coordinates"]) == 15
    invalid = axis("rxy")
    for grid in (xy, xy(gas)):
        assert "deposit_values" in grid.queries.names()
    for grid in (invalid, invalid(gas)):
        assert "deposit_values" not in grid.queries.names()


def test_sph_weighted_columns_conserve_integrated_field_after_replay(gas):
    gas["h_custom"] = gas["smooth"].in_units("kpc")
    xy = axis("y") @ axis("x")
    q = xy.queries.deposit("temp", method="sph", smooth_field="h_custom", weight_field="mass", field_units="K")
    node = xy.select(q.values, q.weight)
    saved = CalculatorBase.from_key(node.signature_key)(gas)
    weight = np.asarray(saved[q.weight].in_units("Msol"))
    values = np.asarray(saved[q.values].in_units("K"))
    assert weight.sum() == pytest.approx(12)
    assert np.nansum(weight * values) == pytest.approx(2600)


def test_nonuniform_physical_cells_and_exclusive_upper_edge(gas):
    gas.properties.update(a=0.5, h=0.25)
    gas["pos"].units = "kpc a h^-1"
    gas["mass"].units = "Msol h^-1"
    grid = (Bin1D("x", edges=[0, 0.75, 2], include_rightmost=False) @ axis("y"))(gas)
    q = grid.queries.deposit(method="ngp")
    np.testing.assert_allclose(grid[q.cell_measure].in_units("kpc^2"), [[3, 3], [5, 5]])
    np.testing.assert_allclose(grid[q.density].in_units("Msol kpc^-2"), [[4 / 3, 0], [0, 32 / 5]])


def test_vector_fields_keep_property_api_and_invalid_configurations_fail(gas):
    x = axis("x")
    assert ParticleDeposit(x, "pos")(gas)["values"].shape == (2, 3)
    with pytest.raises(ValueError, match="scalar"):
        x[x.queries.deposit("pos").values](gas)
    with pytest.raises(ValueError, match="method"):
        x.queries.deposit(method="unknown")
    with pytest.raises(ValueError, match="periodic"):
        x.queries.deposit(periodic=1)
    with pytest.raises(ValueError, match="two or three"):
        x[x.queries.deposit(method="sph").values](gas)
