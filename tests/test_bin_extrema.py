"""All fields at a cell extremum must come from the same selected member."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinQuery, BinsArray, CalculatorBase, ValueCodec
from pynbodyext.properties import ParticleExtrema


@pytest.fixture
def particles():
    sim = pynbody.new(gas=7)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [0.1, 0.2, 0.3, 0.5, 1.5, 1.6, 3]
    sim["y"][:] = [0.1, 1, 1, 1, 0.5, 1.6, 1]
    sim["vel"] = SimArray(np.arange(21).reshape(7, 3) * 1000, "m s^-1")
    sim["rho"] = SimArray([2.0, 3, 3, 1, np.inf, np.nan, 4], "Msol kpc^-3")
    sim["temp"] = SimArray([10.0, np.nan, 50, 45, 0, 0, 11], "K")
    sim["iord"] = np.array([0, 2**63 + 1, 2**63 + 2, 3, 4, 5, 6], dtype=np.uint64)
    return sim


def grid():
    return Bin1D("x", edges=[0, 1, 2, 2.5]) @ Bin1D("y", edges=[0, 1, 2])


def test_extrema_on_grid_agree_with_particle_extrema_and_archive(particles):
    axis = grid()
    high = axis.queries.extrema("rho")
    low = axis.queries.extrema("rho", mode="min")
    keys = [high.group_id, high.value, high.id, high.index, high.valid, high.tie_count, high.sample("temp")]
    keys.extend(high.sample("vel", component=i) for i in range(3))
    keys.extend((high.sample("pos", component=0), low.value, low.index))
    recipe = axis.with_active(keys)
    replay = CalculatorBase.from_key(recipe.signature_key)
    codec = ValueCodec(portable_only=True)
    live = replay(particles)
    reference = ParticleExtrema(axis, "rho", fields=("temp", "vel", "pos"))(particles)
    for measured in (live, codec.decode(codec.encode(live))):
        for name in ("group_id", "index", "valid", "value", "tie_count", "id"):
            np.testing.assert_array_equal(measured[getattr(high, name)], reference[name])
        np.testing.assert_array_equal(measured[high.index], [[0, 1], [-1, -1], [-1, -1]])
        np.testing.assert_array_equal(measured[high.tie_count], [[1, 2], [0, 0], [0, 0]])
        assert measured[high.valid].dtype.kind == "b"
        assert measured[high.id].dtype == np.uint64
        assert int(measured[high.id][0, 1]) == 2**63 + 1
        assert measured[high.id][0, 0] == measured[high.id][2, 0] == 0
        assert measured[high.valid][0, 0] and not measured[high.valid][2, 0]
        assert np.isnan(measured[high.sample("temp")][0, 1])
        assert measured[low.index][0, 1] == 3 and measured[low.value][0, 1] == 1
        assert measured[high.sample("pos", component=0)].in_units("kpc")[0, 1] == pytest.approx(0.4)
        for i in range(3):
            field = measured[high.sample("vel", component=i)]
            np.testing.assert_allclose(field.in_units("km s^-1"), reference["fields"]["vel"][..., i])
            assert np.isnan(field[2]).all()


def test_extrema_are_exact_uint64_and_scoped_to_the_view(particles):
    ordered = particles[[2, 1, 2, 0, 6]]
    grid1d = Bin1D("x", edges=[0, 1, 2])(ordered)
    peak = grid1d.queries.extrema("iord", id_field=None)
    np.testing.assert_array_equal(grid1d[peak.index], [0, -1])
    np.testing.assert_array_equal(grid1d[peak.tie_count], [2, 0])
    assert int(grid1d[peak.value][0]) == 2**63 + 2
    assert grid1d[peak.value].dtype == np.uint64
    assert grid1d[peak.sample("temp")][0] == 50
    with pytest.raises(ValueError, match="id_field"):
        _ = peak.id


def test_extrema_share_winners_and_do_not_touch_unrequested_columns(particles, monkeypatch):
    from pynbodyext.calculate.bins.extrema import bin_indices

    live = grid()(particles)
    high = live.queries.extrema("rho", id_field="absent")
    calls = []

    def counted(*args, **kwargs):
        calls.append(None)
        return bin_indices(*args, **kwargs)

    monkeypatch.setattr("pynbodyext.calculate.bins.extrema.bin_indices", counted)
    assert live[high.value] is live[high.sample("rho")]
    live[high.index]
    live[high.sample("vel", component=0)]
    live[high.sample("vel", component=1)]
    with pytest.raises(KeyError):
        live[high.id]
    with pytest.raises(KeyError):
        live[high.sample("no_companion")]
    assert live[high.tie_count][0, 1] == 2
    assert len(calls) == 1


def test_extrema_validate_scalar_targets_and_companion_components(particles):
    axis = grid()
    live = axis(particles)
    for factory in (axis.queries.extrema, live.queries.extrema):
        assert get_type_hints(factory)["return"] is type(factory("rho"))
        assert get_type_hints(factory("rho").sample)["return"] == BinQuery[BinsArray]
        for bad in ({"field": ""}, {"field": "rho", "mode": "median"}, {"field": "rho", "id_field": 3}):
            with pytest.raises(ValueError):
                factory(**bad)
    with pytest.raises(ValueError, match="scalar"):
        live[live.queries.extrema("vel").value]
    high = axis.queries.extrema("rho")
    for component in (-1, True, 1.5):
        with pytest.raises(ValueError, match="component"):
            high.sample("vel", component=component)
    for field, component in (("vel", None), ("vel", 3), ("temp", 0)):
        with pytest.raises(ValueError, match="component"):
            live[high.sample(field, component=component)]
    with pytest.raises(ValueError, match="integer"):
        live[live.queries.extrema("rho", id_field="temp").id]


def test_gadget_extrema_sample_velocity_at_the_most_dense_member(subfind):
    gas = subfind.halos()[0].gas
    axis = Bin1D("x", nbins=4)
    grid1d = axis(gas)
    peak = axis.queries.extrema("rho", id_field=None)
    speed = grid1d[peak.sample("vel", component=1)]
    density = np.asarray(gas["rho"])
    velocity = np.asarray(gas["vel"], float) * gas["vel"].units.ratio("km s^-1", **gas.conversion_context())
    for i in range(grid1d.nbins):
        rows = np.flatnonzero(grid1d.model.particle_bin == i)
        if len(rows):
            best = rows[np.argmax(density[rows])]
            assert grid1d[peak.index][i] == best
            assert speed[i] == pytest.approx(velocity[best, 1])
