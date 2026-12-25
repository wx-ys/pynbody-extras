"""Arc-length integration in static velocity and magnetic vector fields."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.fields import ParticleDeposit, SPHSample
from pynbodyext.properties.streamlines import SPHStreamline, Streamline, streamline


@pytest.fixture
def grid():
    e = np.arange(-3.5, 4.0)
    z, x, y = np.meshgrid(*((e[:-1] + 0.5,) * 3), indexing="ij")
    return {
        "axes": ("z", "x", "y"),
        "edges": (e,) * 3,
        "values": SimArray(np.stack([0 * z + 2, 0 * y, 0 * x], -1), "km s^-1"),
        "B": SimArray(np.stack([-y, x, z * 0], -1), "g^1/2 cm^-1/2 s^-1"),
        "temp": SimArray(500 + 3 * x, "K"),
    }


def test_joint_samples_and_remainders(grid):
    out = streamline(grid, [0] * 3, "250 pc", 0.6, fields=("temp",))
    arc = np.array([-0.6, -0.5, -0.25, 0, 0.25, 0.5, 0.6])
    np.testing.assert_allclose(out["position"][:, 0], arc)
    np.testing.assert_allclose(out["arc_length"].in_units("pc"), 1000 * arc)
    np.testing.assert_allclose(out["fields"]["temp"].in_units("K"), 500 + 3 * arc)
    np.testing.assert_allclose(out["coverage"], 1)
    assert out["termination"] == {"forward": "length", "backward": "length"}


def test_rk4_circle_convergence_and_stagnation(grid):
    errors = []
    for n in (20, 40):
        r = streamline(grid, [1, 0, 0], step=2 * np.pi / n, length=2 * np.pi, field="B", direction="forward")
        errors.append(np.linalg.norm(np.asarray(r["position"][-1]) - [1, 0, 0]))
        assert len(r["arc_length"]) == n + 1
    assert errors[1] < errors[0] / 10 and errors[1] < 2e-5
    r = streamline(grid, [0, 0, 0], 0.5, 2, field="B")
    assert r["position"].shape == (1, 3)
    assert set(r["termination"].values()) == {"stagnation"}


def test_periodicity_mask_and_boundary(grid):
    r = streamline(grid, [3, 0, 0], 0.25, 1, direction="forward")
    assert r["termination"] == {"forward": "boundary"}
    assert r["arc_length"][-1] == 0.5
    grid["periodic"] = True
    r = streamline(grid, [3, 0, 0], 0.25, 1, direction="forward")
    np.testing.assert_allclose(r["position"][-1], [4, 0, 0])
    np.testing.assert_array_equal(r["crossings"][-1], [1, 0, 0])
    grid["values"][3, 3, 3] = np.nan
    r = streamline(grid, [0] * 3, 0.5, 2)
    assert r["coverage"][0] == 0
    assert set(r["termination"].values()) == {"no_support"}


def test_sph_cached_index_and_pipeline_replay(monkeypatch):
    from pynbodyext.extensions._shared import streamlines as module

    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0.5] * 3, [1.5, 0.5, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    sim["rho"] = SimArray([1.0, 2.0], "Msol kpc^-3")
    sim["smooth"] = SimArray([0.75, 0.5], "kpc")
    sim["vel"] = SimArray([[2.0, 0, 0], [1.0, 0, 0]], "km s^-1")
    sim["temp"] = SimArray([100.0, 200.0], "K")
    calls = []
    tree = module.cKDTree

    def record(*args, **kwargs):
        calls.append(1)
        return tree(*args, **kwargs)

    monkeypatch.setattr(module, "cKDTree", record)
    x, y, z = [Bin1D(a, edges=[0, 1, 2] if a == "x" else [0, 1]) for a in "xyz"]
    fields = Pipeline({key: ParticleDeposit(x @ y @ z, key, weight_field="mass") for key in ("vel", "temp")})
    seed = SimArray([1000, 500, 500], "pc")
    calc = Pipeline(
        {
            "sample": Streamline(seed, 0.25, "500 pc", field="vel", fields=["temp"], source=fields),
            "smooth_line": SPHStreamline(seed, 0.25, 0.5, fields=("temp",)),
        }
    )
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(sim)))
    assert calls == [1]
    sph = data["smooth_line"]
    check = SPHSample(sph["position"], "temp")(sim)
    np.testing.assert_allclose(sph["fields"]["temp"], check["values"])
    np.testing.assert_allclose(sph["coverage"], check["coverage"])
    np.testing.assert_allclose(sph["position"], data["sample"]["position"])
    np.testing.assert_allclose(data["sample"]["fields"]["temp"], np.linspace(100, 200, 5))


def test_sph_unwrapped_track_and_missing_support():
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[0.1, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0], "Msol")
    sim["rho"] = SimArray([1.0], "Msol kpc^-3")
    sim["smooth"] = SimArray([0.5], "kpc")
    sim["vel"] = SimArray([[2.0, 0, 0]], "km s^-1")
    base = SPHStreamline([1.9, 0, 0], 0.1, 0.3, direction="forward")
    result = base(sim)
    assert result["termination"] == {"forward": "no_support"}
    assert np.isnan(result["vector"]).all()
    periodic = SPHStreamline([1.9, 0, 0], 0.1, 0.3, direction="forward", box_size="2 kpc")
    result = CalculatorBase.from_key(periodic.signature_key)(sim)
    np.testing.assert_allclose(result["position"][:, 0], [1.9, 2.0, 2.1, 2.2])
    np.testing.assert_array_equal(result["crossings"][:, 0], [0, 1, 1, 1])
    check = SPHSample(result["position"], "vel", box_size=2)(sim)
    np.testing.assert_allclose(result["coverage"], check["coverage"])


def test_scalars_can_be_missing_independently_of_vector_field(grid):
    grid["temp"][3, 3, 3] = np.nan
    result = streamline(grid, [0] * 3, 0.5, 1, fields=("temp",))
    np.testing.assert_allclose(result["fields"]["temp"], [497, np.nan, np.nan, np.nan, 503])
    assert (result["coverage"] == 1).all()
    with pytest.raises(ValueError, match="aligned"):
        streamline(
            {"speed": grid, "T": grid | {"values": grid["temp"], "periodic": True}},
            [0] * 3,
            0.5,
            1,
            field="speed",
            fields=("T",),
        )


def test_negative_temperature_before_interpolation(grid):
    grid["temp"][3, 3, 3] = -1
    with pytest.raises(ValueError, match="temp"):
        streamline(grid, [0.5, 0, 0], 0.5, 1, fields=("temp",))


@pytest.mark.parametrize(
    "kwargs", [{"field": "temp"}, {"direction": "left"}, {"fields": "temp"}, {"fields": ("values",)}]
)
def test_invalid_arguments(grid, kwargs):
    with pytest.raises(ValueError):
        streamline(grid, [0] * 3, 0.1, 1, **kwargs)
    with pytest.raises(ValueError):
        streamline(grid, [0] * 3, 0, 1)
