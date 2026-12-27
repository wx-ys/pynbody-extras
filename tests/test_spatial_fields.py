"""Shared grid weights, conservation and point samples on particle views."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import GridSample, ParticleDeposit, PPVCube, SPHSample, sample_grid


@pytest.fixture
def gas():
    sim = pynbody.new(gas=4)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = [[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [-1.0, 0.5, 0.5]]
    sim["vel"][:] = [[1, 3, -1], [2, 4, 1], [3, 5, -1], [4, 6, 1]]
    sim["mass"][:] = [2, 8, 3, 4]
    sim["temp"] = SimArray([100, 200, 400, 800], "K")
    sim["smooth"] = SimArray([600, 500, 200, 100], "pc")
    sim["rho"] = SimArray([2, 4, 3, 1], "Msol kpc^-3")
    return sim


def axis(name):
    return Bin1D(name, edges=[0, 1, 2])


def volume():
    return axis("x") @ axis("y") @ axis("z")


def test_cloud_in_cell_edges_vertices_and_density(gas):
    result = ParticleDeposit(volume())(gas)
    assert result["axes"] == ("x", "y", "z")
    expected = np.ones((2, 2, 2))
    expected[0, 0, 0] += 2
    expected[1, 1, 1] += 3
    np.testing.assert_allclose(result["values"].in_units("Msol"), expected)
    np.testing.assert_allclose(result["density"].in_units("Msol kpc^-3"), expected)
    np.testing.assert_allclose(result["x_edges"].in_units("pc"), [0, 1000, 2000])
    assert result["periodic"] is False


def test_ngp_matches_membership_in_nonuniform_cells_and_exclusive_right(gas):
    bins = Bin1D("x", edges=[0, 1, 2], include_rightmost=False)
    r = ParticleDeposit(bins, method="ngp")(gas)
    np.testing.assert_allclose(r["values"], [2, 8])
    np.testing.assert_allclose(sample_grid(r, [[0.5], [1], [2]], method="ngp"), [2, 8, np.nan])
    other = Bin1D("y", edges=[0, 0.75, 3]) @ axis("x")
    result = ParticleDeposit(other, method="ngp")(gas)
    np.testing.assert_allclose(result["density"], np.array([[2 / 0.75, 0], [0, 11 / 2.25]]))
    assert (result["x_axis"], result["y_axis"]) == ("y", "x")


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
def test_signed_vector_field_weights_and_empty_cells(gas, method):
    bins = volume()
    data = ParticleDeposit(bins, "vel", method=method, weight_field="mass", field_units="m s^-1")(gas)
    assert data["values"].shape == (2, 2, 2, 3) and "density" not in data
    weight = data["weight"].in_units("Msol")
    np.testing.assert_allclose(weight.sum(), 13)
    sparse = ParticleDeposit(bins, "vel", method=method, weight_field="mass")(gas[:1])
    empty = np.asarray(sparse["weight"]) == 0
    assert empty.any() and not empty.all()
    assert np.isnan(sparse["values"][empty]).all()
    total = np.nansum(np.asarray(weight)[..., None] * np.asarray(data["values"].in_units("km s^-1")), axis=(0, 1, 2))
    np.testing.assert_allclose(total, [27, 53, 3])


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
def test_periodic_respects_grid_translation_and_fully_wraps_centres(gas, method):
    calc = ParticleDeposit(volume(), method=method, periodic=True)
    a = calc(gas)
    gas["pos"][:] += [6, -8, 10]
    b = calc(gas)
    np.testing.assert_allclose(a["values"], b["values"])
    np.testing.assert_allclose(a["values"].sum(), 17)
    np.testing.assert_allclose(sample_grid(a, [0.0, 0.0, 0.0]), sample_grid(a, [2.0, -4.0, 6.0]))


def test_cic_and_grid_sampling_are_adjoint_on_nonuniform_mesh(gas):
    bins = Bin1D("z", edges=[0.0, 1.0, 4.0]) @ Bin1D("y", edges=[0.0, 0.8, 3.0]) @ axis("x")
    pos = np.asarray(gas["pos"])[:, ::-1]
    for periodic in (True, False):
        data = ParticleDeposit(bins, periodic=periodic)(gas)
        data["probe"] = SimArray(np.arange(8).reshape((2, 2, 2)), "K")
        sampled = sample_grid(data, SimArray(pos * 1000, "pc"), field="probe")
        expected = (np.asarray(data["values"]) * np.asarray(data["probe"])).sum()
        assert sampled.units == units.Unit("K")
        np.testing.assert_allclose(np.nansum(np.asarray(sampled) * np.asarray(gas["mass"])), expected)
        if not periodic:
            assert np.isnan(sampled[-1])


def test_linear_interpolation_exact_interior_clamped_outer_and_invalid_outside():
    grid = {
        "x_edges": SimArray([0, 1, 3], "kpc"),
        "y_edges": SimArray([0, 2, 4], "kpc"),
        "values": SimArray([[4, 10], [7, 13]], "K"),
    }
    actual = sample_grid(grid, [[1, 1.5], [0, 0], [-0.1, 1.5], [3, 4]])
    np.testing.assert_allclose(actual, [6.5, 4, np.nan, 13])
    grid["values"] = SimArray([[1.0, np.nan], [np.nan, np.nan]], "K")
    assert sample_grid(grid, [0.5, 1]) == 1
    assert np.isnan(sample_grid(grid, [1, 1.5]))


def test_masked_grid_samples_exclude_hidden_values_but_keep_valid_components():
    data = np.ma.array([[10, 20], [30, 40]], mask=[[False, True], [False, False]])
    data.units = units.K
    grid = {"x_edges": [0, 1, 2], "values": data}
    samples = sample_grid(grid, [[0.5], [1.0], [1.5]])
    np.testing.assert_allclose(samples.in_units("K"), [[10, np.nan], [20, np.nan], [30, 40]])
    np.testing.assert_allclose(sample_grid(grid, [0.7], method="ngp"), [10, np.nan])


def test_sample_spectra_preserves_velocity_channels(gas):
    cube = PPVCube(axis("x") @ axis("y"), [-2, 0, 2])(gas)
    samples = sample_grid(cube, [[0.5, 0.5], [1.0, 1.0]], field="cube")
    np.testing.assert_allclose(samples.in_units("Msol"), [[2, 0], [1.25, 2]])
    assert samples.shape == (2, 2)


def test_cosmological_coordinates_and_other_fields_are_detached_in_physical_units(gas):
    gas.properties.update(a=0.5, h=0.25)
    gas["peculiar"] = SimArray([3, 4, 5, 6], "km s^-1 a h^-1")
    q = SimArray([[0.7, 0.7, 0.7]], "kpc a h^-1")
    calc = SPHSample(q, "peculiar")
    data = CalculatorBase.from_key(calc.signature_key)(gas)
    np.testing.assert_allclose(data["values"].in_units("km s^-1"), [8.0])
    data = ParticleDeposit(axis("x"), "peculiar", method="ngp")(gas)
    np.testing.assert_allclose(data["values"].in_units("km s^-1"), [6.0, 18.0])


def test_scaled_point_units_are_exact_through_sph_replay(gas):
    gas.properties.update(a=0.5, h=0.25)
    scale = 1.23456789
    coords = SimArray([[0.3, 0.3, 0.3]], "1.23456789 kpc a h^-1")
    query = SPHSample(coords, "temp")
    expected = SPHSample(np.asarray(coords) * scale * 2, "temp")(gas)
    for calc in (query, CalculatorBase.from_key(query.signature_key)):
        result = calc(gas)
        np.testing.assert_allclose(result["values"], expected["values"], rtol=1e-13)
        np.testing.assert_allclose(result["coverage"], expected["coverage"], rtol=1e-13)


def test_small_batches_preserve_sparse_and_duplicate_queries(gas, monkeypatch):
    from pynbodyext.kernels import sampling

    points = np.array([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [9.0, 9.0, 9.0]])
    expected = SPHSample(points, "vel")(gas)
    grids = {method: ParticleDeposit(volume(), method=method)(gas) for method in ("sph", "cic")}
    monkeypatch.setattr(sampling, "_BATCH", 2)
    for key, values in SPHSample(points, "vel")(gas).items():
        np.testing.assert_allclose(values, expected[key])
    for method, grid in grids.items():
        np.testing.assert_allclose(ParticleDeposit(volume(), method=method)(gas)["values"], grid["values"])


def test_sph_normalizes_at_boundary_with_unresolved_particle(gas):
    gas["smooth"][:] = [1000, 800, 1, 2000]  # fixture stores integral pc
    single = gas[:1]
    result = ParticleDeposit(volume(), method="sph")(single)
    d = np.linalg.norm(np.indices((2, 2, 2)), axis=0)
    values = CubicSplineKernel().value(d, 1.0)
    np.testing.assert_allclose(result["values"], 2 * values / values.sum())
    # The tiny kernel at r=(2,2,2) reaches no centre. Deposit locally.
    tiny = ParticleDeposit(volume(), method="sph")(gas[2:3])
    np.testing.assert_allclose(tiny["values"][1, 1, 1], 3)
    np.testing.assert_allclose(ParticleDeposit(axis("x") @ axis("y"), method="sph")(gas)["values"].sum(), 13)


def test_sph_volume_interpolation_and_raw_density(gas):
    points = SimArray([[750, 750, 750], [2000, 2000, 2000], [9000, 0, 0]], "pc")
    data = SPHSample(points, "temp")(gas)
    d = np.sqrt(3) / 4
    h = np.array([0.6, 0.5])
    weights = CubicSplineKernel().value(d / h, 1.0) / h**3 * [1, 2]
    expected = np.dot(weights, [100, 200]) / weights.sum()
    np.testing.assert_allclose(data["values"].in_units("K"), [expected, 400, np.nan])
    np.testing.assert_allclose(data["coverage"][0], weights.sum())
    assert data["coverage"][-1] == 0
    density = SPHSample(points, "rho", normalize=False)(gas)
    np.testing.assert_allclose(density["values"].in_units("Msol kpc^-3")[0], np.dot(weights, [2, 4]))
    assert density["values"][-1] == 0


def test_periodic_sph_sampling_and_vector_units(gas):
    sample = SPHSample([2.5, 0.5, 0.5], "vel", box_size="2000 pc", field_units="m s^-1")(gas[:1])
    np.testing.assert_allclose(sample["values"], [1000, 3000, -1000])
    assert sample["coverage"].shape == ()


def test_combined_replay_keeps_arbitrary_points_and_physical_units(gas):
    gas.properties.update(a=0.5, h=0.25)
    gas["pos"].units = "kpc a h^-1"
    gas["mass"].units = "Msol h^-1"
    points = SimArray(np.tile([1000.0, 1000.0, 1000.0], (128, 1)), "pc")
    grid = ParticleDeposit(volume()).filter(FamilyFilter("gas"))
    measure = Pipeline(
        {"grid": grid, "sample": GridSample(points, field="density", source=grid), "sph": SPHSample(points, "temp")}
    )
    replay = CalculatorBase.from_key(measure.signature_key)
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(replay(gas)))
    np.testing.assert_allclose(out["grid"]["density"].in_units("Msol kpc^-3")[0, 0, 0], 1.5)
    np.testing.assert_allclose(out["sample"].in_units("Msol kpc^-3"), np.full(128, 1.5))
    np.testing.assert_allclose(out["sph"]["values"], np.full(128, 100))
    np.testing.assert_allclose(out["grid"]["x_edges"], [0, 2, 4])


@pytest.mark.parametrize("method", ["ngp", "cic", "sph"])
def test_empty_selection_and_unpopulated_weighted_cells(gas, method):
    with pytest.warns(UserWarning, match="no particles"):
        result = ParticleDeposit(volume(), method=method)(gas[:0])
    np.testing.assert_array_equal(result["values"], np.zeros((2, 2, 2)))
    with pytest.warns(UserWarning, match="no particles"):
        avg = ParticleDeposit(volume(), "temp", method=method, weight_field="mass")(gas[:0])
    assert np.isnan(avg["values"]).all()


def test_shape_and_units_errors(gas):
    with pytest.raises(ValueError, match="Cartesian"):
        ParticleDeposit(Bin1D("r", edges=[0, 1]))(gas)
    with pytest.raises(ValueError, match="method"):
        ParticleDeposit(volume(), method="invalid")(gas)
    with pytest.raises(ValueError, match="bins"):
        ParticleDeposit(volume().filter(FamilyFilter("gas")))(gas)
    with pytest.raises(ValueError):
        SPHSample([[1.0, 2.0]], "temp")(gas)
    with pytest.raises(units.UnitsException):
        ParticleDeposit(volume(), "vel", field_units="K")(gas)
    with pytest.raises(units.UnitsException):
        sample_grid(ParticleDeposit(volume())(gas), SimArray([1, 2, 3], "s"))
    with pytest.raises(ValueError):
        sample_grid({"x_edges": [0, 2, 1], "values": [1, 2]}, [1])
    with pytest.raises(ValueError):
        sample_grid({"x_edges": [0, 1, 2], "values": [1]}, [1])


@pytest.mark.parametrize("method", ["ngp", "cic"])
@pytest.mark.parametrize("periodic", [False, True])
def test_strided_channel_samples_keep_spatial_indices_and_adjoint_weights(monkeypatch, method, periodic):
    from pynbodyext.kernels import grids

    rng = np.random.default_rng(489)
    shape = (5, 7, 9)
    edges = tuple(np.r_[0.0, np.cumsum(rng.uniform(0.5, 1.5, n))] for n in shape)
    box = np.array([edge[-1] for edge in edges])
    coordinates = rng.uniform(-0.2, 1.2, (47, 3)) * box
    coordinates[:7] = 0.4 * box
    coordinates[7] = 0.0
    coordinates[8] = [0.5 * edge[1] for edge in edges]
    values = SimArray(rng.normal(size=(*shape[::-1], 2)).transpose(2, 1, 0, 3), "K")
    assert not values.flags.c_contiguous
    grid = {"values": values, "periodic": periodic, "edges": edges}
    active = (
        np.ones(len(coordinates), dtype=bool) if periodic else np.all((coordinates >= 0) & (coordinates < box), axis=1)
    )
    points = coordinates[active] % box
    weights = rng.normal(size=len(points))
    pairs = grids._stencil(points, edges, method, periodic, batch=5)
    deposit, _ = grids._accumulate(weights, pairs, int(np.prod(shape)), None)
    expected = np.sum(deposit.reshape(*shape, 1) * np.asarray(values), axis=(0, 1, 2))

    # Counting reconstructed indices avoids dependence on machine speed.
    restored = []
    unravel = np.unravel_index

    def record(indices, *args, **kwargs):
        restored.append(np.size(indices))
        return unravel(indices, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(grids, "_BATCH", 7)
        patch.setattr(np, "unravel_index", record)
        samples = sample_grid(grid, coordinates, method=method)

    assert np.isnan(samples[~active]).all()
    np.testing.assert_allclose(weights @ np.asarray(samples.in_units("K"))[active], expected, atol=1e-13)
    assert sum(restored) == 0


def test_real_gas_cube_conserves_mass_and_temperature_weight(subfind):
    gas = subfind.halos()[0].gas
    bins = Bin1D("x", nbins=7) @ Bin1D("y", nbins=5) @ Bin1D("z", nbins=9)
    m = np.asarray(gas["mass"].in_units("Msol"), dtype=float)
    t = np.asarray(gas["temp"].in_units("K"), dtype=float)
    for method in ("cic", "sph"):
        data = ParticleDeposit(bins, "temp", method=method, weight_field="mass", field_units="K")(gas)
        np.testing.assert_allclose(data["weight"].sum(), m.sum(), rtol=2.0e-6)
        np.testing.assert_allclose(
            np.nansum(np.asarray(data["weight"]) * np.asarray(data["values"])), m @ t, rtol=2.0e-6
        )
