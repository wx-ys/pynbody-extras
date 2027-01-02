"""Integration with existing fields, graph sharing, tracer IDs and portable stores."""

import json
import subprocess
import sys

import numpy as np
import pytest
from pynbody.array import SimArray
from stellar_helpers import field, tracers

from pynbodyext import properties as p, viz
from pynbodyext.analysis import schwarzschild as sc
from pynbodyext.calculate import Bin1D, CalculatorBase, InMemoryResultStore, Pipeline, ValueCodec
from pynbodyext.filters import FamilyFilter


def test_one_graph_field_track_frequency_and_occupation_replay():
    sim = tracers([0.8, 0.4, -1.0, 0.99])
    sim["mass"][:] = 1.0e10
    potential = p.PotentialExpansion(2.0, nmax=0, lmax=0)
    track = p.OrbitIntegration(
        [[1, 0, 0], [1.5, 0, 0]], [[0, 100, 0], [0, 110, 0]], dt=0.2, steps=512, source=potential
    )
    freq = p.OrbitFrequencies(n_terms=2, classify=True, source=track)
    lib = p.OrbitOccupations(max_samples=64, seed=5, classify=True, source=track)
    graph = Pipeline({"field": potential, "track": track, "library": lib, "frequencies": freq})
    recipe = CalculatorBase.from_key(graph.signature_key)
    assert recipe.signature_key == graph.signature_key
    assert lib.signature_key != p.OrbitOccupations(max_samples=64, seed=3, classify=True, source=track).signature_key
    codec = ValueCodec(portable_only=True)
    store = InMemoryResultStore(codec=codec)
    run = recipe.run(sim, store=store)
    result = store.fetch(run.store_ref).value
    value = result["library"]
    assert isinstance(value, sc.OrbitLibrary)
    assert value.backend == result["track"].backend in ("native", "numpy")
    hit = recipe.run(sim, store=store)
    assert hit.from_store and hit.value["library"].component_backends == value.component_backends
    assert len(value.dwell) == 64
    np.testing.assert_allclose(value.omega, result["frequencies"].omega, equal_nan=True)
    np.testing.assert_array_equal(value.family, result["frequencies"].family)
    assert sc.build_library(result["track"], max_samples=64, classify=True, seed=5).signature == value.signature
    view = value.project(viz.Camera([0, 0, 0], [0, 0.6, 0.8], 8.0, 8.0, (6, 5)))
    fit = value.fit(view.constraint("F", view.predict([1.0, 1.0])), total_mass=2.0)
    payload = json.dumps([graph.signature_key, codec.encode((value, view, fit))])
    # Test registration in a fresh process using the portable, non-native decoder.
    code = """
import json,sys
sys.modules["pynbodyext._native"]=None
from pynbodyext.calculate import CalculatorBase,ValueCodec
key,encoded=json.load(sys.stdin)
lib,matrix,fit=ValueCodec(portable_only=True).decode(encoded)
assert lib.signature==matrix.library_signature==fit.library_signature
assert abs(matrix.predict(fit).F.sum()-2.)<1.e-10
assert CalculatorBase.from_key(key).signature_key==key
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], input=payload, text=True, check=True)
    with pytest.raises(TypeError, match="OrbitTrack"):
        p.OrbitOccupations(source=potential)(sim)


def test_measured_stars_keep_provenance_and_never_inherit_fit_masses(tmp_path):
    model = field()
    sim = tracers([0.92, 0.83, 0.51, -0.93, 0.24, 0.88, 0.77, 0.89])
    center = np.array([21.0, 5.0, 7.0])
    bulk = np.array([13.0, 15.0, 0.0])
    sim["pos"][:] += center
    sim["vel"][:] += bulk
    stars = p.StellarKinematics(model, axis=(0.0, 0.0, 1.0), center=center, bulk_velocity=bulk)
    result = p.StellarDecomposition("circularity", source=stars)(sim)
    labels = result.particle_array(sim).copy()
    starts = p.orbit_starts(result, tags={"age": SimArray(np.arange(len(sim)) * 100, "Myr")})
    starts.save(tmp_path / "launch.h5")
    starts = sc.OrbitStarts.load(tmp_path / "launch.h5")
    np.testing.assert_array_equal(starts.ids, sim["iord"])
    np.testing.assert_allclose(starts.tags["age"], np.arange(len(sim)) * 0.1)
    np.testing.assert_allclose(starts.settings["source_frame"]["center"], center)
    np.testing.assert_allclose(starts.position, np.asarray(sim["pos"]) - center)
    np.testing.assert_allclose(starts.velocity, np.asarray(sim["vel"]) - bulk)
    lib = p.build_library(result.features.potential, starts, dt=0.1, steps=192)
    view = lib.project(viz.Camera([0, 0, 0], [0, 0.6, 0.8], 6.0, 6.0, 8))
    target = view.observe(result)
    np.testing.assert_allclose(target.F.sum(), 16.0)
    fit = lib.fit(view.constraint("F", target), total_mass=80.0, regularization=0.05)
    np.testing.assert_array_equal(fit.source_ids, sim["iord"])
    assert fit.weights.sum() == pytest.approx(80)
    np.testing.assert_array_equal(sim["mass"], 2.0)
    np.testing.assert_array_equal(result.particle_array(sim), labels)
    assert "iord" not in lib.resample(fit, 12).snapshot().keys()
    np.testing.assert_allclose(lib.epsilon, result.features.epsilon, atol=1.0e-4)


def test_cylindrical_plus_spherical_rotating_native_against_portable_reference():
    from native_helpers import require_native

    require_native()
    sim = tracers([0.8, 0.7, -0.96, 0.42, 0.8, -0.7, 0.1, 0.85])
    sim["mass"][:] = 1.0e9
    halo = p.PotentialExpansion(2, nmax=0, lmax=0)
    disc = p.CylindricalExpansion(
        radii=np.linspace(0.0, 6.0, 21), heights=np.linspace(-4.0, 4.0, 25), softening=0.65, mmax=2, nphi=12, threads=1
    )
    model = (halo + disc)(sim)
    q = np.array([[1.0, 0, 0], [0, 1.0, 0.1], [1.2, 0.7, -0.1]])
    s = p.orbit_starts(q, [[0, 80, 0], [-75, 0, 0], [42, -44, 1.0]])
    camera = viz.Camera([0, 0, 0], [0, 1, 1], 7.0, 8.0, (13, 12))

    def run(backend):
        lib = p.build_library(
            model,
            s,
            dt=0.25,
            steps=256,
            batch_size=2,
            workers=2,
            backend=backend,
            pattern_speed=14.0,
            start=11.0,
            phase=0.3,
        )
        assert lib.valid.all()
        view = lib.project(camera, velocity_edges=[-200, -10, 10, 200])
        target = view.predict([1.0, 2.0, 4.0])
        fit = lib.fit(view.constraint("losvd", target), total_mass=7.0)
        return lib, view, fit

    ref, a, x = run("numpy")
    actual, b, y = run("native")
    assert ref.signature != actual.signature
    np.testing.assert_allclose(ref.jacobi, actual.jacobi, rtol=1.0e-11)
    np.testing.assert_allclose(ref.replay().velocity, actual.replay().velocity, rtol=1.0e-9, atol=1.0e-10)
    for key in a.fields:
        np.testing.assert_allclose(a.matrix(key).toarray(), b.matrix(key).toarray(), rtol=1.0e-9, atol=1.0e-10)
    np.testing.assert_allclose(x.weights, y.weights, atol=1.0e-7)
    grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-2, 0, 2]) @ Bin1D("z", edges=[-1, 0, 1])
    with pytest.raises(ValueError, match="unscoped"):
        actual.intrinsic(grid.filter(FamilyFilter("star")))
