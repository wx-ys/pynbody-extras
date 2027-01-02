"""Clock quadrature, frame alignment, integration evidence and archive safeguards."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.orbits import integrate_orbit
from pynbodyext.analysis.potential import fit_cylindrical_potential, fit_potential, isochrone_potential
from pynbodyext.analysis.schwarzschild import OrbitLibrary, OrbitSample, build_library, orbit_starts, start_space
from pynbodyext.calculate import ValueCodec
from pynbodyext.kernels.orbit_occupation import time_measure
from pynbodyext.kernels.orbit_units import KPC_PER_MYR


def oscillator(q):
    return (q * q).sum(axis=1) * 5000, -10000 * q


def circles(n=4):
    r = np.linspace(1, 2, n)
    return orbit_starts(
        r[:, None] * [1, 0, 0], r[:, None] * [0, 100, 0], ids=np.arange(n, dtype=np.uint64) + 2**63, tags={"age": r}
    )


def test_quadrature_nonuniform_backward_and_invalid_clock():
    np.testing.assert_allclose(time_measure(np.array([0, 1, 3, 8])), np.array([1, 3, 7, 5]) / 16)
    np.testing.assert_allclose(time_measure(np.array([8, 3, 1, 0])), np.array([5, 7, 3, 1]) / 16)
    for time in [[0, 1, 1], [3, 1, 2], [1], [0, np.nan]]:
        with pytest.raises(ValueError):
            time_measure(np.array(time))


@pytest.mark.parametrize("dt", [0.2, -0.2])
def test_rotating_library_preserves_inertial_los_and_replays_original_track(dt):
    starts = circles(1)
    options = dict(dt=dt, steps=512, stride=2, method="yoshida4", pattern_speed=100, phase=0.7, start=-31.5)
    track = integrate_orbit(oscillator, starts.position, starts.velocity, **options)
    lib = build_library(track, max_samples=None)
    sample = lib.replay()
    assert not lib.sampled and lib.invariant == "jacobi"
    # Exact corotation would give zero Jacobi in this oscillator. A zero denominator is unresolved.
    assert lib.reason[0] == "undefined_drift" and not len(sample.mass)
    lib = build_library(track, max_samples=None, max_drift=None)
    sample = lib.replay()
    angle = 0.7 - 31.5 * 100 * KPC_PER_MYR
    np.testing.assert_allclose(sample.position[:, 0], np.cos(angle), atol=2e-7)
    np.testing.assert_allclose(sample.velocity[:, 1], 100 * np.cos(angle), atol=2e-5)
    np.testing.assert_allclose(np.linalg.norm(sample.velocity, axis=1), 100, atol=1e-5)
    back = lib.replay(inertial=True)
    np.testing.assert_allclose(back.position, track.position[:, 0], atol=1e-13)
    np.testing.assert_allclose(back.velocity, track.velocity[:, 0], atol=1e-12)
    np.testing.assert_allclose(back.time, track.time)
    np.testing.assert_allclose(back.mass[[0, -1]], 0.5 / 256)
    np.testing.assert_allclose(back.mass[1:-1], 1 / 256)
    assert lib.duration.in_units("Gyr") == pytest.approx(0.1024)
    tagged = build_library(track, starts, max_drift=None)
    np.testing.assert_array_equal(tagged.starts.ids, starts.ids)
    with pytest.raises(ValueError, match="ordered initial"):
        build_library(track, circles(2))


def test_exact_and_stratified_time_measures_signatures_and_convergence(tmp_path):
    args = dict(dt=0.1, steps=1000, seed=16, batch_size=2)
    dense = build_library(oscillator, circles(), max_samples=None, **args)
    bounded = build_library(oscillator, circles(), max_samples=128, **args)
    disk = tmp_path / "orbits.h5"
    other = build_library(oscillator, circles(), max_samples=128, path=disk, workers=2, **args)
    assert dense.signature != bounded.signature == other.signature
    assert "blocks" not in other and "archive" in other
    assert other.sampled and len(other.dwell) == 128
    assert np.all(other.valid)
    np.testing.assert_allclose(other.mean_radius, np.linspace(1, 2, 4), rtol=2e-5)
    np.testing.assert_allclose(other.circularity, 1, atol=1e-8)
    np.testing.assert_allclose(bounded.mean_radius, dense.mean_radius)
    np.testing.assert_array_equal(other.replay().time, bounded.replay().time)
    approx = other.replay().position.reshape(4, 128, 3).mean(axis=1)
    expected = np.einsum("i,jik->jk", dense.dwell, dense.replay().position.reshape(4, 1001, 3))
    np.testing.assert_allclose(approx, expected, atol=0.02)
    for lazy in True, False:
        loaded = OrbitLibrary.load(disk, lazy=lazy)
        np.testing.assert_array_equal(loaded.replay().position, other.replay().position)
        np.testing.assert_array_equal(loaded.starts.ids, circles().ids)
        assert loaded.signature == bounded.signature
    copy = tmp_path / "copy.h5"
    other.save(copy)
    with pytest.raises(FileExistsError):
        other.save(copy)
    with pytest.raises(ValueError, match="OrbitSample"):
        OrbitSample.load(copy)
    with pytest.raises(ValueError, match="replaced"):
        other["archive"] = (str(copy), other.archive[1])
        other.replay()
    for patch in [dict(seed=12), dict(steps=999), dict(phase=0.3), dict(max_drift=None)]:
        trial = build_library(oscillator, circles(), max_samples=128, **(args | patch))
        assert trial.signature != bounded.signature


def test_failure_isolation_and_frozen_field_boundaries():
    from native_helpers import require_native

    require_native()
    disk = fit_cylindrical_potential(
        [[0, 0, 0]], [1e10], radii=[0, 1, 2, 3], heights=[-2, -1, 0, 1, 2], softening=1, mmax=0, nphi=4, threads=1
    )
    field = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0) + disk
    s = orbit_starts([[1, 0, 0], [5, 0, 0], [2.9, 0, 0]], [[0, 90, 0], [0, 100, 0], [2000, 0, 0]])
    for backend in "native", "numpy":
        lib = build_library(field, s, dt=0.05, steps=48, backend=backend)
        assert lib.backend == backend and lib.component_backends == (backend, backend)
        assert lib.reason.tolist() == ["ok", "outside_field", "outside_field"]
        assert lib.valid.tolist() == [True, False, False]
        assert np.all(lib.replay().orbit_index == 0)
        with pytest.raises(ValueError, match="invalid"):
            lib.replay([1, 0, 1])


def test_spherical_reference_circularity_classification_and_adaptive_clock():
    field = fit_potential([[1, 0, 0]], [1e10], basis="plummer", scale_radius=1, nmax=0, lmax=0)
    speed = np.sqrt(-float(field.acceleration([1, 0, 0])[0]))
    s = orbit_starts([[1, 0, 0]] * 2, [[0, speed, 0], [0, -speed, 0]])
    lib = build_library(field, s, dt=0.5, steps=1500, classify=True, method="dop853")
    np.testing.assert_allclose(lib.epsilon, [1, -1], atol=2e-5)
    np.testing.assert_allclose(lib.circularity, [1, -1], atol=1e-8)
    assert lib.family.tolist() == ["tube", "tube"]
    assert (lib.min_step < 0.5).all() and (lib.accepted_steps > 1500).all()
    assert (lib.effective_cycles > 10).all()
    assert lib.family_counts == {"tube": 2}
    assert np.all(lib.max_relative_error < 1e-8)
    codec = ValueCodec(portable_only=True)
    read = codec.decode(codec.encode(lib))
    np.testing.assert_array_equal(read.replay().velocity, lib.replay().velocity)


def test_validity_and_resampling_do_not_reassign_stellar_ids(tmp_path):
    lib = build_library(oscillator, circles(), dt=0.2, steps=256, escape_radius=1.5)
    assert lib.reason.tolist() == ["ok", "ok", "escape_radius", "escape_radius"]
    assert np.all(lib.starts.ids == circles().ids)
    w = SimArray([1, 3, 0, 0], "1e3 Msol")
    sample = lib.resample(w, 20000, seed=45)
    assert sample.mass.sum() == pytest.approx(4000)
    assert sample.orbit_index.mean() == pytest.approx(0.75, abs=0.01)
    np.testing.assert_array_equal(sample.source_ids, lib.starts.ids[sample.orbit_index])
    np.testing.assert_array_equal(sample.position, lib.resample(w, 20000, seed=45).position)
    path = tmp_path / "stars.h5"
    sample.save(path)
    read = OrbitSample.load(path)
    stars = read.snapshot()
    np.testing.assert_array_equal(stars.star["vel"], sample.velocity)
    np.testing.assert_array_equal(stars.star["mass"], sample.mass)
    assert "iord" not in stars.star.keys()
    with pytest.raises(ValueError, match="positive"):
        lib.resample(np.zeros(4), 10)
    early = build_library(oscillator, circles(), dt=0.1, steps=8, min_cycles=2, classify=True)
    assert early.status_counts == {"short_baseline": 4}
    assert not early.valid.any() and early.family.tolist() == ["unclassified"] * 4


def test_untrusted_inputs_and_frame_mismatch(tmp_path):
    import h5py

    p = fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    s = start_space(p, [1, 0, 0], 1000, pattern_speed=20)
    assert build_library(p, s, dt=1, steps=2).integration["pattern_speed"] == 20
    with pytest.raises(ValueError, match="same rotating frame"):
        build_library(p, s, dt=1, steps=2, pattern_speed=-10)
    with pytest.raises(ValueError, match="same potential"):
        build_library(p + p, s, dt=1, steps=2)
    with pytest.raises(ValueError, match="same potential"):
        build_library(oscillator, s, dt=1, steps=2)
    path = tmp_path / "broken.h5"
    with h5py.File(path, "w") as f:
        f.attrs["format"] = "pynbodyext.orbit-blocks.v1"
    with pytest.raises(ValueError, match="incomplete"):
        OrbitLibrary.load(path)

    def broken(q):
        raise ValueError("invalid user field")

    with pytest.raises(ValueError, match="invalid user field"):
        build_library(broken, circles(), dt=1, steps=2)

@pytest.mark.parametrize("backend", ["native", "nonexistent_a7", None])
def test_compiled_backend_conflict_precedes_integration_and_archive(tmp_path, backend):
    model = isochrone_potential(1e10, 1)
    prepared = model.compile(backend="numpy")
    path = tmp_path / "conflict.h5"
    for field in (model, prepared):
        with pytest.raises(ValueError, match="backend|analytic"):
            build_library(field, circles(), dt=0.1, steps=24, backend=backend, path=path)
        assert not path.exists()


def test_prepared_evidence_survives_reuse_and_portable_round_trip(tmp_path):
    field = isochrone_potential(1e10, 1).compile(backend="numpy")
    assert field.backend == "numpy" and field.component_backends == ("numpy",)
    auto = build_library(field, circles(), dt=0.1, steps=24)
    explicit = build_library(field, circles(), dt=0.1, steps=24, backend="numpy")
    assert auto.signature == explicit.signature
    assert auto.field_id == build_library(isochrone_potential(1e10, 1), circles(), dt=0.1, steps=24).field_id
    assert auto.requested_backend == "auto" and explicit.requested_backend == "numpy"
    path = tmp_path / "archive.h5"
    explicit.save(path)
    for lib in (auto, explicit, OrbitLibrary.load(path)):
        assert lib.backend == "numpy" and lib.component_backends == ("numpy",)
    track = integrate_orbit(field, circles().position, circles().velocity, dt=0.1, steps=24)
    measured = build_library(track)
    assert measured.field_id == "track" and measured.backend == track.backend == "numpy"
    callback = build_library(oscillator, circles(), dt=0.1, steps=24)
    assert callback.backend == "external" and not callback.component_backends


def test_auto_reports_each_resolved_component_and_preserves_preparation(monkeypatch):
    from native_helpers import require_native

    from pynbodyext.kernels import _orbit_units

    require_native()
    model = isochrone_potential(1e10, 1) + fit_potential([[1, 0, 0]], [1e9], nmax=0, lmax=0)
    prepared = model.compile()
    monkeypatch.setattr(_orbit_units, "_native_symbol", lambda name: None)
    auto = build_library(prepared, circles(), dt=0.1, steps=24)
    assert auto.backend == "mixed" and auto.component_backends == ("numpy", "native")
    with pytest.raises(ValueError, match="backend"):
        build_library(prepared, circles(), dt=0.1, steps=24, backend="numpy")
    fallback = build_library(model, circles(), dt=0.1, steps=24)
    assert fallback.backend == "numpy" and fallback.component_backends == ("numpy", "numpy")
    assert auto.signature != fallback.signature

def test_adaptive_groups_are_numerical_inputs_but_workers_are_not():
    def library(batch, workers):
        return build_library(oscillator, circles(), dt=0.1, steps=24, method="dop853", batch_size=batch, workers=workers)

    one = library(2, 1)
    assert one.adaptive_batch_stops == (2, 4)
    assert one.signature == library(2, 2).signature
    other = library(3, 1)
    assert other.adaptive_batch_stops == (3, 4)
    assert one.signature != other.signature
