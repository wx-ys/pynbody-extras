"""Independent physical controls from a graph through two SQLite readers and a refresh."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_calibrated_measurements import feedback

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, CalculatorBase, ConstantProperty, Pipeline, RecordRef
from pynbodyext.sql import SQLAlchemyResultStore


def spectrum():
    sim = pynbody.new(gas=2)
    sim.properties.update(a=1.0, h=1.0)
    sim["pos"] = SimArray([[0.25, 0.25, 0], [0.75, 0.25, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    sim["vel"].units = "km s^-1"
    sim["vz"][:] = [-5, 4]

    def make(ref):
        ref.properties["h"] = 0.5
        sky = Bin1D("x", 0, SimArray(1.0, "kpc a", sim=ref), 1) @ Bin1D("y", edges=[0, 1])
        velocity = np.ma.array(SimArray(2500.0, "m s^-1 h^-1", sim=ref), mask=False)
        return p.PPVCube(sky, [-10, 0, 10], systemic_velocity=ConstantProperty(velocity))

    def measure(data):
        assert float(data["systemic_velocity"].in_units("km s^-1")) == 5
        return tuple(p.ppv_spectrum(data).in_units("Msol"))

    # Both rows fall in [-10, 0) after the velocity shift. The first
    # aperture includes one solar mass and the second includes all four.
    return sim, make, "a", measure, [(1, 0), (4, 0)]


@pytest.mark.parametrize("example", [feedback, spectrum])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_saved_graph_and_refresh_keep_original_calibrations(tmp_path, example, order):
    sim, make, factor, measure, expected = example()
    refs = [pynbody.new(dm=1), pynbody.new(dm=1)]
    for ref, scale in zip(refs, (0.5, 1.0), strict=True):
        ref.properties[factor] = scale
    graph = Pipeline({str(i): make(refs[i]) for i in order})
    recipe = graph.signature_key
    identity = ("sim", example.__name__, 1)
    url = f"sqlite:///{tmp_path / 'control.sqlite'}"
    writer = SQLAlchemyResultStore(url)
    try:
        first = graph.run(sim, store=writer, sim_identity=lambda _: identity)
        assert first.ok and not first.from_store
        pin = RecordRef.from_json(first.store_ref.to_json())
    finally:
        writer.engine.dispose()

    # Change the live calibration. Only the serialized recipe supplies the
    # old epoch to the new computation after the original engine is closed.
    for ref in refs:
        ref.properties[factor] = 0.25
    restored = CalculatorBase.from_key(recipe)
    reader = SQLAlchemyResultStore(url)
    writer = SQLAlchemyResultStore(url)
    try:
        hit = restored.run(sim, store=reader, sim_identity=lambda _: identity, cache=False)
        assert hit.from_store and hit.store_ref == pin
        fresh = restored.run(sim, store=writer, sim_identity=lambda _: identity, reuse=False)
        assert not fresh.from_store and fresh.store_ref != pin
        assert reader.list_versions(pin) == [pin, fresh.store_ref]
        for result in (first, hit, fresh, reader.fetch(pin), reader.fetch(fresh.store_ref)):
            assert [measure(result.value[str(i)]) for i in (0, 1)] == expected
    finally:
        reader.engine.dispose()
        writer.engine.dispose()
