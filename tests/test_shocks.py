"""Analytic hydrodynamic jumps and simulator-supplied diagnostics."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.directional import DirectionalCGM
from pynbodyext.properties.shocks import DirectionalShocks, ShockDiagnostics, shock_jumps


def states():
    # Mach 3, gamma=5/3. Compression 3, pressure jump 11, sound speed 1 km/s.
    return (
        {"rho": 1e-24, "pressure": 6e-15, "temp": 100.0, "vel": [3.0, 0, 0]},
        {"rho": 3e-24, "pressure": 66e-15, "temp": 1100 / 3, "vel": [1.0, 0, 0]},
    )


def test_jump_speed_translation_orientation_and_pressure_balance():
    a, b = states()
    for translation in ([0.0, 0, 0], [92.0, 4, 1]):
        u, d = ({**state, "vel": SimArray((np.array(state["vel"]) + translation) * 1000, "m s^-1")} for state in (a, b))
        x = shock_jumps(u, d, [1, 0, 0], frame="box")
        assert x["consistent"] and x["candidate"] and not x["contact"]
        assert x["mach"] == pytest.approx(3)
        assert x["velocity_drop"].in_units("km s^-1") == pytest.approx(2)
        assert float(x["shock_speed"]) == pytest.approx(translation[0], abs=1e-12)
        reverse = shock_jumps(u, d, [-1, 0, 0], frame="box")
        assert not reverse["candidate"]
    inconsistent = shock_jumps(a, {**b, "temp": 2000}, [1, 0, 0], frame="box")
    assert inconsistent["candidate"] and not inconsistent["consistent"]
    contact = shock_jumps(a, {**a, "rho": 3e-24, "temp": 100.0 / 3}, [1, 0, 0], frame="box")
    assert contact["contact"] and not contact["candidate"]
    uniform = shock_jumps(a, a, [1, 0, 0], frame="box")
    assert not uniform["contact"] and not uniform["candidate"] and np.isnan(uniform["mach"])


@pytest.fixture
def gas():
    s = pynbody.new(gas=4)
    s["pos"] = SimArray([[500.0, 0, 0], [1500, 0, 0], [0, 500, 0], [0, 1500, 0]], "pc")
    s["mass"] = SimArray([1.0, 2, 3, 4], "g")
    s["vel"] = SimArray([[3.0, 0, 0], [1, 0, 0], [0, -1, 0], [0, -3, 0]], "km s^-1")
    s["rho"] = SimArray([1.0, 3, 3, 1], "1e-24 g cm^-3")
    s["temp"] = SimArray([100.0, 1100 / 3, 1100 / 3, 100], "K")
    s["p"] = SimArray([1.0, 11, 11, 1], "6e-15 erg cm^-3")
    s["shock"] = np.array([1, 0, 2, 0])
    s["normal"] = np.array([[2.0, 0, 0], [0, 0, 0], [0, -1, 0], [0, 0, 0]])
    s["shock_mach"] = np.array([3.0, 0, 3, 0])
    return s


def test_vectorized_jumps_tangential_shear_and_missing_state():
    a, b = states()
    up, down = ({k: np.stack((v, v)) for k, v in state.items()} for state in (a, b))
    down["vel"][1, 1] = 9.0
    out = shock_jumps(up, down, [1, 0, 0], frame="halo")
    np.testing.assert_array_equal(out["consistent"], [True, False])
    np.testing.assert_allclose(out["tangential_change"], [0.0, 9.0])
    with pytest.raises(ValueError):
        shock_jumps(up, b, [1, 0, 0], frame="halo")
    down["temp"][0] = np.nan
    with pytest.raises(ValueError):
        shock_jumps(up, down, [1, 0, 0], frame="halo")


def test_empty_budget_ignores_unflagged_placeholders(gas):
    gas["shock"][:] = 0
    gas["diss"] = SimArray(np.full(len(gas), np.nan), "erg s^-1")
    out = ShockDiagnostics(
        "shock",
        frame="box",
        mach_field="shock_mach",
        normal_field="normal",
        dissipation_field="diss",
        dissipation_basis="power",
    )(gas)
    assert out["flagged_count"] == 0
    assert float(out["total_power"]) == 0.0
    assert np.isnan(out["normal"]).all() and np.isnan(out["mach"]).all()


def test_directional_existing_candidates_and_empty_directions(gas):
    source = DirectionalCGM([0, "1 kpc", 2000], np.eye(3), [1, 1, 1])
    node = DirectionalShocks(source, frame="galaxy")
    recipe = Pipeline({"boundary": source, "review": node})
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(gas)))
    out = data["review"]
    np.testing.assert_array_equal(out["consistent"], [True, True, False])
    np.testing.assert_allclose(out["mach"], [3.0, 3.0, np.nan])
    np.testing.assert_allclose(out["candidate_radius"], data["boundary"]["candidate_radius"])
    np.testing.assert_allclose(out["normal"], [[1, 0, 0], [0, -1, 0], [np.nan] * 3])
    assert out["frame"] == "galaxy"
    gas["temp"][:] = 1
    assert not node(gas)["candidate"].any()


@pytest.mark.parametrize(
    "basis,unit,total",
    [("power", "erg s^-1", 4), ("specific", "erg g^-1 s^-1", 10), ("volume", "erg cm^-3 s^-1", 4e24)],
)
def test_only_flagged_budget_and_typed_fields(gas, basis, unit, total):
    gas["diss"] = SimArray([1.0, 100, 3, 100], unit)
    node = ShockDiagnostics(
        "shock",
        frame="lab",
        normal_field="normal",
        mach_field="shock_mach",
        dissipation_field="diss",
        dissipation_basis=basis,
    )
    out = CalculatorBase.from_key(node.signature_key)(gas)
    assert out["flagged_count"] == 2
    np.testing.assert_array_equal(out["flagged"], [True, False, True, False])
    np.testing.assert_allclose(out["normal"][[0, 2]], [[1, 0, 0], [0, -1, 0]])
    np.testing.assert_allclose(out["mach"], [3.0, np.nan, 3.0, np.nan])
    assert float(out["total_power"].in_units("erg s^-1")) == pytest.approx(total)
    assert out["frame"] == "lab"


def test_unknown_calibration_counts_only_and_no_raw_rate_guess(gas):
    gas["raw"] = np.ones(len(gas))
    x = ShockDiagnostics("shock", frame="box", dissipation_field="raw")(gas)
    assert "total_power" not in x and x["flagged_count"] == 2
    with pytest.raises(ValueError, match="unit"):
        ShockDiagnostics("shock", frame="box", dissipation_field="raw", dissipation_basis="power")(gas)
    with pytest.raises(ValueError):
        ShockDiagnostics("shock", frame="box", dissipation_basis="specific")(gas)
    gas["normal"][0] = 0
    with pytest.raises(ValueError):
        ShockDiagnostics("shock", frame="box", normal_field="normal")(gas)


@pytest.mark.parametrize("kwargs", [{"gamma": 1}, {"tolerance": -1}, {"frame": ""}, {"normal": [0, 0, 0]}])
def test_invalid_jump_assumptions(kwargs):
    with pytest.raises(ValueError):
        shock_jumps(*states(), **{"normal": [1, 0, 0], "frame": "lab", **kwargs})
