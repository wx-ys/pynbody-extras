"""Round-trip the complete calculator graph and its portable detached products."""

import csv
import json
import subprocess
import sys

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, InMemoryResultStore, Pipeline, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import (
    CylindricalExpansion,
    FrequencyMap,
    OrbitFrequencies,
    OrbitIntegration,
    OrbitTrack,
    PotentialExpansion,
    PotentialModel,
    fit_cylindrical_potential,
    fit_potential,
)


def snapshot():
    sim = pynbody.new(star=8, dm=12)
    sim["pos"] = SimArray(np.random.default_rng(13).normal(size=(20, 3)), "kpc")
    sim["mass"] = SimArray(np.full(20, 1e7), "Msol")
    return sim


def test_two_selections_one_field_and_pinned_record():
    from native_helpers import require_native

    require_native()
    sim = snapshot()
    r = SimArray(np.linspace(0, 10000, 21), "pc")
    z = np.linspace(-10, 10, 41)
    opts = {"radii": r, "heights": z, "softening": "0.7 kpc", "mmax": 2, "nphi": 16, "threads": 1}
    disk = CylindricalExpansion(**opts).filter(FamilyFilter("star"))
    halo = PotentialExpansion(1.0, nmax=0, lmax=0).filter(FamilyFilter("dm"))
    total = halo + disk
    expected = fit_potential(sim.dm, scale_radius=1.0, nmax=0, lmax=0) + fit_cylindrical_potential(sim.star, **opts)
    r[:] = 0
    z[:] = 0
    orbit = OrbitIntegration([1.0, 0, 0], [0, 13.0, 0], dt=2, steps=128, method="dop853", source=total)
    analysis = OrbitFrequencies(source=orbit, classify=True)
    graph = Pipeline({"model": total, "track": orbit, "map": analysis})
    recipe = CalculatorBase.from_key(graph.signature_key)
    assert graph.signature_key == recipe.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    result = recipe.run(sim, store=store)
    read = store.fetch(result.store_ref).value
    assert isinstance(read["model"], PotentialModel)
    assert isinstance(read["track"], OrbitTrack)
    assert isinstance(read["map"], FrequencyMap)
    assert [c["count"] for c in read["model"].components] == [12, 8]
    np.testing.assert_allclose(read["model"].acceleration([1, 0, 0]), expected.acceleration([1, 0, 0]))
    np.testing.assert_allclose(read["map"].omega, read["track"].frequency_map().omega, equal_nan=True)
    assert read["track"].method == "dop853"


def test_cold_import_replay_and_automatic_source_fallback():
    sim = snapshot()
    field = PotentialExpansion(1.0, nmax=1, lmax=2)
    calc = OrbitIntegration([1.0, 0, 0], [0, 20.0, 0], dt=0.5, steps=50, source=field)
    analysis = OrbitFrequencies(source=calc)
    values = Pipeline({"model": field, "track": calc, "map": analysis})(sim)
    codec = ValueCodec(portable_only=True)
    payload = json.dumps([analysis.signature_key, codec.encode(values)])
    code = """
import json,sys
import numpy as np
sys.modules["pynbodyext._native"]=None
from pynbodyext.calculate import ValueCodec,CalculatorBase
key,payload=json.load(sys.stdin)
v=ValueCodec(portable_only=True).decode(payload)
assert type(v["map"]).__name__=="FrequencyMap"
assert not any(m.startswith("pynbodyext.extensions.properties.") for m in sys.modules)
ref=v["track"]
again=v["model"].integrate(ref.position[0],ref.velocity[0],dt=.5,steps=50)
np.testing.assert_allclose(again.position,ref.position,atol=1.e-11)
assert CalculatorBase.from_key(key).signature_key==key
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], input=payload, text=True, check=True)


@pytest.mark.parametrize("theta", [0, 0.3])
def test_cylindrical_sampling_retains_gravity_kernel(theta, tmp_path):
    from native_helpers import require_native

    require_native()
    from pynbodyext.properties import direct_field

    sim = pynbody.new(star=1)
    sim["pos"] = SimArray(np.zeros((1, 3)), "kpc")
    sim["mass"] = SimArray([2e9], "Msol")
    opts = {
        "radii": [0, 0.4, 0.8, 2],
        "heights": [-1, 0, 0.1, 1],
        "softening": 0.8,
        "theta": theta,
        "mmax": 0,
        "nphi": 1,
        "threads": 1,
    }
    calc = CylindricalExpansion(**opts, kernel="spline")
    assert calc.signature_key != CylindricalExpansion(**opts).signature_key
    model = CalculatorBase.from_key(calc.signature_key)(sim)
    path = tmp_path / "spline.npz"
    model.save(path)
    saved = PotentialModel.load(path)
    assert saved.components[0]["kernel"] == "spline"
    points = np.outer(opts["radii"], [1, 0, 0])
    ref = direct_field(sim, softening=0.8, kernel="spline", threads=1)
    np.testing.assert_allclose(saved.potential(points), ref(points)[0], rtol=1e-12)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    np.savez(path, **(fields | {"c0_kernel": "unknown"}))
    with pytest.raises(ValueError, match="kernel"):
        PotentialModel.load(path)


def test_reject_unknown_sampling_kernel_before_gravity():
    from pynbodyext.properties import direct_field

    with pytest.raises(ValueError, match="kernel"):
        CylindricalExpansion([0, 1, 2, 3], [-2, -1, 0, 1], 1, kernel="none")
    with pytest.raises(ValueError, match="kernel"):
        direct_field(snapshot(), softening=0.2, kernel="unknown")


def test_cylindrical_configuration_errors():
    kw = {"radii": [0.0, 1.0, 2.0, 3.0], "heights": [-1.0, 0.0, 1.0, 2.0], "softening": 0.2}
    for bad in [
        {"radii": [1, 2, 3, 4]},
        {"heights": [0, 1, 2, 3]},
        {"softening": 0},
        {"nphi": 8, "mmax": 4},
        {"theta": -1.0},
    ]:
        with pytest.raises(ValueError):
            CylindricalExpansion(**(kw | bad))


def test_recipe_keeps_the_measured_bar_orientation():
    field = PotentialExpansion(2.0)
    track = OrbitIntegration([1, 0, 0], [0, 30, 0], dt=1, steps=100, source=field, pattern_speed=30)
    graph = OrbitFrequencies(source=track, bar_angle=SimArray(20.0, "deg"))
    replay = CalculatorBase.from_key(graph.signature_key)
    assert graph.signature_key == replay.signature_key
    result = replay(snapshot())
    assert float(result.bar_angle) == pytest.approx(np.deg2rad(20.0))


def test_standalone_example_saves_a_reusable_model_and_frequency_map(tmp_path):
    from examples.orbits import run

    folder = tmp_path / "orbits"
    track, result = run(folder)
    model = PotentialModel.load(folder / "model.npz")
    assert model.components[0]["basis"] == "plummer"
    assert track.position.shape == (4097, 24, 3)
    assert np.isfinite(result.ratios).all()
    assert np.percentile(track.max_relative_error, 95) < 1e-3
    assert (folder / "map.png").read_bytes().startswith(b"\x89PNG")
    rows = np.genfromtxt(folder / "lines.csv", names=True, delimiter=",")
    np.testing.assert_allclose(rows["omega_x"], result.omega[:, 0])
    with (folder / "lines.csv").open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert len(records) == 24
    assert np.median(rows["max_relative_frequency_change"]) < 1e-4
    for i, record in enumerate(records):
        assert record["family_candidate"] in ("unclassified", result.family[i])
        if record["family_candidate"] != "unclassified":
            assert float(record["max_relative_frequency_change"]) <= 0.01
        assert record["possible_line_switch"] == str(result.possible_line_switch[i].any())
    with pytest.raises(FileExistsError):
        run(folder)
