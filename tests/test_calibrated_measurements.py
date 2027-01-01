"""A reference epoch belongs to the parameter, even when the target is unchanged."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline


def feedback():
    sim = pynbody.new(dm=1)
    opts = {"radiative_efficiency": 0.1, "coupling": 0.05}
    sim["M"] = SimArray([1e8], "Msol")
    sim["md"] = 0.05 * p.black_hole_accretion([1e8], [0.0], **opts)["eddington_rate"]

    def make(ref):
        pivot = SimArray(1.0e8, "Msol h^-1", sim=ref)
        return p.BlackHoleAccretion(
            "M", "md", **opts, transition=(0.1, pivot, 2.0, 1.0), low_efficiency=0.2
        )

    def state(value):
        return round(float(value["threshold"][0]), 7), bool(value["high_state"][0])

    # 0.1 (M / pivot)^2 on the same input, with pivots 2e8 and 1e8 Msol.
    return sim, make, "h", state, [(0.025, True), (0.1, False)]


def surface():
    sim = pynbody.new(gas=8)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["pos"][:] = np.indices((2, 2, 2)).reshape(3, -1).T + 0.5
    sim["mass"][:] = [3] * 4 + [1] * 4
    grid = p.ParticleDeposit(
        Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2]) @ Bin1D("z", edges=[0, 1, 2])
    )

    def make(ref):
        return p.IsoSurface(SimArray(0.25, "Msol kpc^-3 a^-3", sim=ref), source=grid)

    def area(value):
        return float(value["area"].in_units("kpc^2"))

    # A threshold of 2 crosses the unit square. 0.25 is below both layers.
    return sim, make, "a", area, [1.0, 0.0]


@pytest.mark.parametrize("example", [feedback, surface])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_independent_pipeline_and_store_agree(example, order):
    sim, make, factor, measure, expected = example()
    refs = [pynbody.new(dm=1), pynbody.new(dm=1)]
    for ref, scale in zip(refs, (0.5, 1.0), strict=True):
        ref.properties[factor] = scale
    first, second = (make(refs[i]) for i in order)
    a, b = (expected[i] for i in order)
    assert (measure(first(sim)), measure(second(sim))) == (a, b)
    together = Pipeline({"first": first, "second": second})(sim)
    assert (measure(together["first"]), measure(together["second"])) == (a, b)
    assert first.signature_key != second.signature_key
    store = InMemoryResultStore()
    start = first.run(sim, store=store)
    other = second.run(sim, store=store, cache=False)
    assert not start.from_store and not other.from_store
    assert (measure(start.value), measure(other.value)) == (a, b)
    hit = make(refs[order[1]]).run(sim, store=store)
    assert hit.from_store and hit.store_ref == other.store_ref
    assert measure(hit.value) == measure(second.run(sim, store=store, reuse=False).value) == b
    for calc, target in ((first, a), (second, b)):
        assert measure(CalculatorBase.from_key(calc.signature_key)(sim)) == target


@pytest.mark.parametrize("example", [feedback, surface])
def test_calibration_replay_without_live_reference_snapshot(example):
    _, make, factor, _, expected = example()
    ref = pynbody.new(dm=1)
    ref.properties[factor] = 0.5
    text = make(ref).to_signature().to_json()
    code = """
import json, sys
from test_calibrated_measurements import feedback, surface
from pynbodyext.calculate import CalculatorBase
example = {"feedback": feedback, "surface": surface}[sys.argv[1]]
sim, _, _, measure, _ = example()
calc = CalculatorBase.from_signature(sys.stdin.read())
print(json.dumps(measure(calc(sim))))
"""
    reply = subprocess.run(
        [sys.executable, "-c", code, example.__name__], input=text, text=True, check=True, capture_output=True,
        cwd=Path(__file__).parent,
    )
    assert json.loads(reply.stdout.strip().splitlines()[-1]) == json.loads(json.dumps(expected[0]))
