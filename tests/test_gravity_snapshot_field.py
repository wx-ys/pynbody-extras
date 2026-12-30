"""Detached, reusable snapshot gravity in a fixed cosmological context."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

require_native()

from pynbodyext.gravity import Gravity, KernelKind, MeshRefinement, calculate_gravity, prepare_gravity

ALL = ("potential", "acceleration", "tidal")


def _sources():
    sim = pynbody.new(dm=48)
    rng = np.random.default_rng(706)
    sim["pos"] = SimArray(rng.uniform(0, 8, (len(sim), 3)), "kpc a h^-1")
    sim["mass"] = SimArray(rng.uniform(0.01, 2.0, len(sim)), "1e10 Msol h^-1")
    sim.properties.update(a=0.25, h=0.5)
    return sim


@pytest.mark.parametrize(
    "method", ["direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"]
)
def test_prepared_snapshot_freezes_mass_coordinates_lengths_and_epoch(method):
    sim = _sources()
    options = {"threads": 1, "method": method}
    if method not in ("direct", "tree", "fmm"):
        options.update(box_size=SimArray(4000.0, "pc"))
    if method in ("pm", "p3m", "treepm", "fmmpm"):
        options.update(mesh=32)
    if method != "pm":
        options.update(softening=SimArray(np.linspace(5, 15, len(sim)), "pc"), kernel=KernelKind.Spline)
    p = SimArray([[500, 2000, 0], [1600, 2100, 3000]], "pc")
    lengths = None if method == "pm" else SimArray([20.0, 5.0], "pc")
    reference = calculate_gravity(sim, p, quantities=ALL, target_softening=lengths, **options)
    self_ref = calculate_gravity(sim, quantities=ALL, **options)
    field = prepare_gravity(sim, **options)
    # A fixed-source field must not follow a new snapshot transform or redshift.
    sim["pos"][:] = 0
    sim["mass"][:] = 1
    sim["pos"].units = "Mpc"
    sim["mass"].units = "kg"
    sim.properties.update(a=0.8, h=0.7)
    if "softening" in options:
        options["softening"][:] = 100
    for target in (p, np.asarray(p) / 500):
        result = field.evaluate(target, quantities=ALL, target_softening=lengths)
        for key in ALL:
            value = getattr(result, key)
            ref = getattr(reference, key)
            assert value.sim is None and ref.sim is sim
            assert value.units == ref.units
            np.testing.assert_allclose(np.asarray(value), np.asarray(ref), rtol=5e-12, atol=0)
    self_result = field.evaluate(quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(
            np.asarray(getattr(self_result, name)), np.asarray(getattr(self_ref, name)), rtol=5e-12, atol=0
        )


def test_prepared_field_keeps_rows_and_allows_snapshot_release():
    sim = _sources()
    parent = weakref.ref(sim)
    rows = np.array([4, 21, 4])
    q = np.array(sim["pos"])[rows]
    field = prepare_gravity(sim, method="direct")
    del sim
    gc.collect()
    assert parent() is None
    self_potential = field.evaluate(quantities="potential").potential
    matched = field.evaluate(q, source_indices=rows, quantities="potential")
    assert matched.acceleration is None
    np.testing.assert_allclose(np.asarray(matched.potential), np.asarray(self_potential)[rows])
    assert np.isneginf(np.asarray(field.evaluate(q).potential)).all()


@pytest.mark.parametrize("method", ["fmm", "tree", "p3m", "ewald"])
def test_concurrent_targets_share_read_only_sources_and_lazy_tidal_fields(method):
    sim = _sources()
    opts = {"box_size": 8} if method in ("p3m", "ewald") else {}
    if method == "p3m":
        opts.update(mesh=32, refinement=MeshRefinement(SimArray([2.0, 2.0, 2.0], "kpc"), SimArray(2.0, "kpc"), 40))
    field = prepare_gravity(sim, method=method, threads=1, **opts)
    q = SimArray(np.random.default_rng(5).random((16, 3)) * 4000, "pc")
    batches = [q, q[::-1], q[::2], q[1::2]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        values = list(pool.map(lambda targets: field.evaluate(targets, quantities=ALL), batches))
    for p, actual in zip(batches, values, strict=True):
        expected = field.evaluate(p, quantities=ALL)
        for key in ALL:
            np.testing.assert_array_equal(np.asarray(getattr(actual, key)), np.asarray(getattr(expected, key)))


@pytest.mark.parametrize("arg", ["positions", "masses", "softening"])
@pytest.mark.parametrize("kind", ["complex", "masked", "bool"])
def test_invalid_source_columns_fail_before_casting_or_caching(arg, kind):
    values = {"positions": np.eye(3), "masses": np.ones(3), "softening": np.full(3, 0.1)}
    if kind == "masked":
        values[arg] = np.ma.array(values[arg], mask=True)
    else:
        values[arg] = values[arg].astype(kind)
    with pytest.raises(ValueError, match=arg):
        Gravity(**values, kernel=KernelKind.Spline)


def test_snapshot_rejects_masked_or_nested_target_lengths_before_unit_stripping():
    sim = _sources()
    with pytest.raises(ValueError, match="masked"):
        prepare_gravity(sim, kernel=KernelKind.Spline, softening=np.ma.array(np.ones(len(sim)), mask=True))
    field = prepare_gravity(sim, softening=0.2, kernel=KernelKind.Spline)
    q = np.ones((1, 3))
    with pytest.raises(ValueError, match="masked"):
        field.evaluate(q, target_softening=np.ma.array([1.0], mask=True))
    with pytest.raises(ValueError, match="whole array"):
        field.evaluate(q, target_softening=[SimArray(0.1, "Mpc")])


def test_real_coordinate_validation_also_covers_tracers_and_grid_origins():
    g = Gravity(np.eye(3), np.ones(3))
    for invalid in (np.ma.array(np.ones(3), mask=[False, True, False]), np.ones(3, dtype=complex)):
        with pytest.raises(ValueError, match="origin"):
            g.prepare("pm", box_size=1.0, origin=invalid)
        for query in (g.direct_potentials, g.tree_accelerations, g.prepare("fmm").evaluate):
            with pytest.raises(ValueError, match="positions"):
                query(invalid[None, :])
    with pytest.raises(ValueError, match="threads"):
        g.prepare("tree", threads=np.timedelta64(1, "s"))
