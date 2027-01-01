"""Independent controls for particle transport, directional wind samples and loading ratios."""

from itertools import permutations

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import MassLoading, ParamSum, PlanarTransport, RadialMassFlux, RadialTransport, WindProfile


def gas(mass, speed, *, unit="km s^-1"):
    sim = pynbody.new(gas=len(mass))
    sim["mass"] = SimArray(np.array(mass, dtype=float), "Msol")
    sim["pos"].units, sim["vel"].units = "kpc", unit
    sim["x"][:] = 1.0
    sim["vx"][:] = speed
    return sim


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_equal_speeds_do_not_choose_the_mass_or_flux_quantile_by_row_order(order):
    sim = gas([1000, 1, 1], [10.0, 10.0, 100.0])
    plan = WindProfile([0, 2], line_of_sight=(1, 0, 0))
    result = plan(sim[list(order)])
    for key in ("mass_velocity", "flux_velocity", "mass_los_velocity", "flux_los_velocity"):
        np.testing.assert_allclose(result[key][0, 1], [10] * 3)
    assert result["profile_definition"]["percentile_method"] == "inverted_cdf"


@pytest.mark.parametrize("method", ["interpolated", "inverted_cdf"])
def test_splitting_a_tied_velocity_preserves_the_declared_estimator(method):
    whole = gas([1001, 1], [10.0, 100.0])
    split = gas([1, 1000, 1], [10.0, 10.0, 100.0])
    plan = WindProfile([0, 2], percentile_method=method)
    clone = CalculatorBase.from_key(plan.signature_key)
    a, b = plan(whole), clone(split)
    for key in ("mass_velocity", "flux_velocity"):
        np.testing.assert_allclose(a[key], b[key], equal_nan=True)
        assert np.isnan(b[key][0, 0]).all()
        assert b[key][0, 1, 1] == pytest.approx(55 if method == "interpolated" else 10)


def test_method_is_a_recipe_choice():
    a = WindProfile([0, 2])
    b = WindProfile([0, 2], percentile_method="interpolated")
    assert a.signature_key != b.signature_key
    with pytest.raises(ValueError, match="percentile_method"):
        WindProfile([0, 2], percentile_method="unknown")


@pytest.mark.parametrize("key", ["axis", "line_of_sight"])
@pytest.mark.parametrize("hidden", [0.0, 100.0])
def test_masked_direction_must_not_select_a_zone_or_projection(key, hidden):
    direction = np.ma.array([1.0, hidden, 0.0], mask=[False, True, False])
    with pytest.raises(ValueError, match="mask"):
        WindProfile([0, 2], **{key: direction})(gas([1], [10.0]))


def test_expansion_rate_uses_the_physical_unit_of_the_wrapped_scalar():
    sim = gas([1], [-50.0])
    sim["x"][:] = 1000.0
    rate = np.ma.array(SimArray(70.0, "km s^-1 Mpc^-1"), mask=False)
    plan = WindProfile([0, 2000], hubble_rate=rate)
    for node in (plan, CalculatorBase.from_key(plan.signature_key)):
        np.testing.assert_allclose(node(sim)["mass_velocity"][0, 1], 20.0)


@pytest.mark.parametrize("model", [RadialTransport, PlanarTransport, WindProfile])
def test_masked_outward_speed_cannot_select_particles(model):
    with pytest.raises(ValueError, match="mask"):
        model([0, 2], vmin=np.ma.array(4.0, mask=True))(gas([1, 2], [3.0, 4.0]))


def test_tangential_roundoff_is_diagnosed_without_losing_a_weak_radial_signal():
    sim = gas([1e6, 1e3], [0.0, 20.0])
    c, s = np.cos(np.radians(3)), np.sin(np.radians(3))
    sim["pos"][0] = [c, s, 0.0]
    sim["vel"][0] = [-200 * s, 200 * c, 0.0]
    result = WindProfile([0, 2], line_of_sight=(0, 1, 0))(sim)
    np.testing.assert_allclose(result["mass_velocity"][0, 1], 20.0)
    np.testing.assert_allclose(result["mass_los_velocity"][0, 1], 0.0)
    assert result["uncertain_count"][0, 1] == 1
    assert result["uncertain_mass"][0, 1] == 1.0e6
    tiny = gas([1.0], [1e-18])
    tiny["vy"][:] = 200.0
    weak = WindProfile([0, 2])(tiny)
    assert weak["uncertain_count"].sum() == 0
    np.testing.assert_allclose(weak["mass_velocity"][0, 1], 1e-18, atol=0)


@pytest.mark.parametrize("order", [np.arange(9), np.array([0, 8, 1, 2, 3, 4, 5, 6, 7]), np.arange(8, -1, -1)])
def test_net_rate_is_reduced_before_units_or_opposite_sides_are_rounded(order):
    sim = gas([1e16, *([1] * 7), 1e16], [1.0] * 8 + [-1.0], unit="kpc Gyr^-1")
    sim["Z"] = SimArray(np.full(9, 0.25), "1")
    part = sim[order]
    shell = RadialTransport([0, 2], metal_fraction_field="Z")(part)
    rates = [RadialMassFlux(0, 2)(part), shell["mass_flux"][0, 0], WindProfile([0, 2])(part)["mass_flux"][0, 1]]
    sim["pos"][:] = [0, 0, 1]
    sim["vel"][:] = [0, 0, 1]
    sim["z"][-1] = -1
    slab = PlanarTransport([0, 2], metal_fraction_field="Z")(sim[order])
    rates.append(slab["mass_flux"][0, 0])
    for budget in (shell, slab):
        np.testing.assert_allclose(budget["metal_mass_flux"].in_units("Msol Gyr^-1"), 3.5 * 0.25)
        np.testing.assert_allclose(budget["kinetic_energy_flux"].in_units("Msol kpc^2 Gyr^-3"), 3.5 * 0.5)
    for rate in rates:
        assert float(rate) == pytest.approx(3.5e-9, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("model", [PlanarTransport, RadialTransport])
@pytest.mark.parametrize("metal", [{"metal_mass_field": "metals"}, {"metal_fraction_field": "Z"}])
def test_metal_transport_needs_the_total_gas_mass_on_the_same_rows(model, metal):
    sim = gas([1.0], [1.0])
    sim["pos"][:] = [0.0, 0.0, 1.0]
    sim["vel"][:] = [0.0, 0.0, 1.0]
    sim["tracer"] = SimArray([0.2], "Msol")
    sim["whole"] = sim["mass"].in_units("kg")
    sim["metals"] = SimArray([0.1], "Msol")
    sim["Z"] = SimArray([0.1], "1")
    with pytest.raises(ValueError, match="total gas mass"):
        model([0, 2], mass_field="tracer", **metal)(sim)
    total = model([0, 2], mass_field="whole", **metal)(sim)
    tagged = model([0, 2], mass_field="tracer")(sim)
    np.testing.assert_allclose(total["metal_mass_flux"], 0.1 * total["mass_flux"])
    np.testing.assert_allclose(tagged["mass_flux"], 0.2 * total["mass_flux"])


def loading():
    flow = RadialTransport([0, 2], direction="outflow", metal_fraction_field="Z")
    return MassLoading(source=Pipeline({"outflow": flow, "sfr": ParamSum("sfr")}))


def test_mass_loading_normalizes_each_rate_before_division():
    source = {"mass_flux": SimArray([[1e8]], "Msol Gyr^-1"), "metal_mass_flux": SimArray([[0.0014]], "Msol yr^-1")}
    result = loading().process({"outflow": source, "sfr": SimArray(0.1, "Msol yr^-1")})
    np.testing.assert_allclose(result["mass_loading"], 1)
    for key in ("outflow_metallicity", "metal_loading"):
        np.testing.assert_allclose(result[key], 0.014)
    np.testing.assert_allclose(source["mass_flux"], 1e8)


@pytest.mark.parametrize(
    "bad", [SimArray([1.0], "Msol"), SimArray([1.0], "km s^-1"), np.array([1.0]), SimArray([-1.0], "Msol yr^-1")]
)
def test_bad_outflow_numerator_is_rejected(bad):
    with pytest.raises(ValueError, match="mass_flux"):
        loading().process({"outflow": {"mass_flux": bad}, "sfr": SimArray(1.0, "Msol yr^-1")})


def test_loading_owns_the_rates_it_normalized_in_a_shared_pipeline():
    sim = gas([2e8], [1.0], unit="kpc Gyr^-1")
    sim["sfr"] = SimArray([0.1], "Msol yr^-1")
    sim["Z"] = SimArray([0.014], "1")
    ratio = loading()
    both = Pipeline({"flow": ratio.source.outputs["outflow"], "loading": ratio})
    measured = CalculatorBase.from_key(both.signature_key)(sim)
    codec = ValueCodec(portable_only=True)
    detached = codec.decode(codec.encode(measured))
    for key in ("mass_flux", "metal_mass_flux", "kinetic_energy_flux", "radial_edges"):
        measured["flow"][key][...] = 10.0
        np.testing.assert_allclose(measured["loading"][key], detached["loading"][key])
    np.testing.assert_allclose(measured["loading"]["mass_loading"], 1)


def test_planar_loading_normalizes_an_extended_provider_through_the_pipeline():
    class PerGyr(PlanarTransport):
        signature_name = "tests.transport_budgets.PerGyr"

        def calculate(self, sim, params=None):
            result = super().calculate(sim, params)
            for key in ("mass_flux", "mass_flux_by_side"):
                result[key] = result[key].in_units("Msol Gyr^-1")
            result["metal_mass_flux_by_side"] = result["metal_mass_flux_by_side"].in_units("Msol Myr^-1")
            return result

    sim = gas([2e8], [1.0], unit="kpc Gyr^-1")
    sim["pos"][:] = [0, 0, 1]
    sim["vel"][:] = [0, 0, 1]
    sim["sfr"] = SimArray([1.0e5], "Msol Myr^-1")
    sim["Z"] = SimArray([0.014], "1")
    flow = PerGyr([0, 2], direction="outflow", metal_fraction_field="Z")
    plan = MassLoading(source=Pipeline({"outflow": flow, "sfr": ParamSum("sfr")}))
    result = plan(sim)
    np.testing.assert_allclose(result["mass_loading"], 1)
    np.testing.assert_allclose(result["metal_loading"], 0.014)
    np.testing.assert_allclose(result["outflow_metallicity"], 0.014)
    for key, expected in (("mass_flux", 0.1), ("metal_mass_flux", 0.0014)):
        sides = result[key + "_by_side"]
        assert sides.units == result[key].units == SimArray(1.0, "Msol yr^-1").units
        np.testing.assert_allclose(sides, [[[0.0, expected]]])


@pytest.mark.parametrize("key", ["metal_mass_flux", "mass_flux_by_side", "metal_mass_flux_by_side"])
def test_loading_rejects_unaligned_rate_axes(key):
    source = {"mass_flux": SimArray([[1.0]], "Msol yr^-1"), key: SimArray([1.0], "Msol yr^-1")}
    with pytest.raises(ValueError, match=key):
        loading().process({"outflow": source, "sfr": SimArray(1.0, "Msol yr^-1")})


@pytest.mark.parametrize("key", ["mass_flux", "sfr"])
def test_loading_rejects_hidden_contributions(key):
    mass = SimArray([[1.0]], "Msol yr^-1")
    sfr = SimArray(1.0, "Msol yr^-1")
    if key == "mass_flux":
        mass = np.ma.array(mass, mask=True)
    else:
        sfr = np.ma.array(sfr, mask=True)
    with pytest.raises(ValueError, match="mask"):
        loading().process({"outflow": {"mass_flux": mass}, "sfr": sfr})


@pytest.mark.parametrize("residual", [-9e-8, -3e-8, 3e-8, 9e-8])
def test_expansion_uses_position_precision_independently_of_peculiar_velocity(residual):
    sim = gas([1.0], [-1.0], unit="kpc Gyr^-1")
    del sim["vel"]
    sim["vel"] = SimArray(np.array([[-1.0, 0.0, 0.0]], dtype=np.float32), "kpc Gyr^-1")
    assert sim["pos"].dtype == np.float64 and sim["vel"].dtype == np.float32
    result = WindProfile([0, 2], hubble_rate=1 + residual)(sim)
    # A float32 velocity permits about 6e-8 error. The expansion uses float64 position.
    unresolved = abs(residual) < np.finfo(np.float32).eps / 2
    assert result["uncertain_count"][0, 1] == int(unresolved)
    flux = result["mass_flux"].in_units("Msol Gyr^-1")[0, 1]
    assert float(flux) == pytest.approx(0.0 if unresolved else residual / 2, abs=3e-16)


@pytest.mark.parametrize("model", [PlanarTransport, RadialTransport])
@pytest.mark.parametrize("single", ["mass", "alias"])
@pytest.mark.parametrize("metal", [{"metal_mass_field": "metals"}, {"metal_fraction_field": "Z"}])
def test_parent_comparison_uses_precision_of_both_stored_columns(model, single, metal):
    sim = gas([1.1, 0.0], [1.0, 1.0])
    sim["pos"][:] = [0, 0, 1]
    sim["vel"][:] = [0, 0, 1]
    sim["alias"] = sim["mass"].copy()
    rounded = sim[single].astype(np.float32)
    del sim[single]
    sim[single] = rounded
    assert sim[single].dtype == np.float32
    sim["Z"] = SimArray([0.25, 0.25], "1")
    sim["metals"] = SimArray([0.275, 0.0], "Msol")
    total = model([0, 2], mass_field="alias", **metal)(sim)
    np.testing.assert_allclose(total["metal_mass_flux"], 0.25 * total["mass_flux"], rtol=6e-8, atol=0.0)
    sim["alias"][0] *= 1 - 2e-6
    with pytest.raises(ValueError, match="total gas mass"):
        model([0, 2], mass_field="alias", **metal)(sim)
    sim["alias"][0] = 1.1
    sim["alias"][1] = 1e-28
    with pytest.raises(ValueError, match="total gas mass"):
        model([0, 2], mass_field="alias", **metal)(sim)


def test_transport_kernels_on_unoccupied_groups_and_resolved_motion():
    from pynbodyext.kernels.moments import group_totals
    from pynbodyext.kernels.radial import radial_projection

    data = np.array([1e16, 1.0, -1e16, 2.0])
    np.testing.assert_array_equal(group_totals(np.array([2, 2, 2, 0]), data, 3), [2.0, 0.0, 1.0])
    np.testing.assert_array_equal(group_totals(np.array([], int), data[:0], 2), [0.0, 0.0])
    pos = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    speed, unresolved = radial_projection(pos, vel, np.ones(2), 1.0)
    np.testing.assert_array_equal(speed, [0.0, 2.0])
    np.testing.assert_array_equal(unresolved, [True, False])
    v, mask = radial_projection(pos[:0], vel[:0], np.empty(0), 0.0)
    assert v.size == mask.size == 0


def test_transport_kernels_reject_missing_and_unassigned_inputs():
    from pynbodyext.kernels.moments import group_totals
    from pynbodyext.kernels.radial import radial_projection

    with pytest.raises(ValueError, match="complete"):
        group_totals(np.array([0]), np.ma.array([1.0], mask=True), 1)
    with pytest.raises(ValueError, match="Group labels"):
        group_totals(np.array([-1]), np.array([1.0]), 1)
    with pytest.raises(ValueError, match="complete"):
        radial_projection(np.ones((1, 3)), np.ma.array([[1.0, 0.0, 0.0]], mask=True), np.ones(1), 0.0)
    with pytest.raises(ValueError, match="positive radii"):
        radial_projection(np.zeros((1, 3)), np.ones((1, 3)), np.zeros(1), 0.0)
