"""Independent distance, sky geometry and coverage checks for snapshot shells."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from test_branch_study import branch

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.fields import ParticleDeposit
from pynbodyext.properties.leaf_grid import LeafGrid
from pynbodyext.properties.lightcone import lightcone_projection, lightcone_shells

# Flat all-Lambda background makes comoving kpc equal redshift * L.
COSMO = {"omegaM0": 0.0, "omegaL0": 1.0, "h": 0.7}
L = 299792.458 / 70 * 1000
Z = {8: 0.75, 9: 0.25}
CAM = {"cosmology": COSMO, "normal": [0, 0, 1], "fov": 30.0, "resolution": 1, "coordinates": "comoving"}


def grid(value=2.0, *, unit="K", size=L / 4, order="xyz", periodic=True):
    return {
        "axes": tuple(order),
        "edges": tuple(SimArray([0.0, size], "kpc") for _ in order),
        "values": SimArray(np.full((1, 1, 1), value), unit),
        "periodic": periodic,
    }


def test_midpoints_are_in_comoving_distance_with_clipping():
    cosmos = {**COSMO, "omegaM0": 1.0, "omegaL0": 0.0}
    out = lightcone_shells({9: 0.0, 5: 0.5, 2: 2.0, 0: 6.0}, 0.8, cosmology=cosmos)
    assert tuple(out["snapshots"]) == (9, 5)

    def eds(z):
        return 2 * L * (1 - 1 / np.sqrt(1 + np.asarray(z)))

    expected = [0.0, eds(0.5) / 2, eds(0.8)]
    np.testing.assert_allclose(out["distance_edges"].in_units("kpc"), expected)
    np.testing.assert_allclose(eds(out["redshift_edges"]), expected)
    assert out["source_redshift"] == 0.8


def test_field_of_view_has_no_gaps_or_overlap_and_correct_solid_angle():
    calls = []

    def load(snap):
        calls.append(snap)
        return grid(2.0) if snap == 9 else grid(5000.0, unit="1e-3 K", order="zxy")

    params = {**CAM, "resolution": (3, 5), "fov": SimArray([20.0, 40.0], "deg")}
    result = lightcone_projection(load, Z, 1, **params, segments=True, redshift_edges=[0, 0.4, 1])
    assert calls == [9, 8]
    assert result["integral"].shape == (3, 5)
    np.testing.assert_allclose(result["coverage"], 1)
    np.testing.assert_allclose(result["shell_coverage"], 1)
    np.testing.assert_allclose(result["integral"].in_units("K Mpc"), (0.4 * 2 + 0.6 * 5) * L / 1e3)
    np.testing.assert_allclose(result["directions"][1, 2], [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(result["directions"], axis=-1), 1)
    a, b = np.deg2rad([10.0, 20.0])
    np.testing.assert_allclose(result["solid_angle"].in_units("sr").sum(), 4 * np.arcsin(np.sin(a) * np.sin(b)))
    s = result["segments"]
    for ray in range(15):
        ix = np.flatnonzero(s["ray_index"] == ray)
        lo, hi = s["near"][ix], s["far"][ix]
        assert lo[0] == pytest.approx(0.0)
        np.testing.assert_allclose(hi[:-1], lo[1:], rtol=1e-13, atol=1e-9)
        assert hi[-1] == pytest.approx(L)
        assert np.all(hi > lo)
        np.testing.assert_allclose(hi - lo, s["length"][ix], atol=1e-9)
    center = s["ray_index"] == 7
    np.testing.assert_array_equal(s["tile"][center, 2], [0, 1, 1, 2, 3])
    np.testing.assert_array_equal(s["snapshot"][center], [9, 9, 8, 8, 8])
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(result))
    np.testing.assert_allclose(restored["integral"], result["integral"])


def test_translated_periodic_boundaries_use_box_relative_tolerance():
    frames = {9: grid(size=3.0), 8: grid(size=3.04)}
    for frame in frames.values():
        frame["edges"] = (SimArray([1e6, 1e6 + float(frame["edges"][0][-1])], "kpc"),) * 3
    with pytest.raises(ValueError, match="periodic"):
        lightcone_projection(frames, {9: 0.0, 8: 1e-5}, 1e-5, **CAM, observer=[1e6] * 3)


def test_physical_boxes_proper_lengths_observer_offset_and_reordered_axes():
    frames = {k: grid(size=L / 4 / (1 + z), order="zxy") for k, z in Z.items()}
    params = {**CAM, "coordinates": "physical", "observer": SimArray([0, 0, -L / 4 * 1000], "pc")}
    out = lightcone_projection(frames, Z, 1.0, **params, path="proper", segments=True)
    length = L / 2 / 1.25 + L / 2 / 1.75
    np.testing.assert_allclose(out["integral"].in_units("K kpc"), 2 * length)
    np.testing.assert_allclose(out["valid_length"], length)
    np.testing.assert_allclose(out["coverage"], 1)
    np.testing.assert_array_equal(out["segments"]["tile"][:, 2], [-1, 0, 1, 2])
    frames[8] = grid(size=L / 4)
    with pytest.raises(ValueError, match="periodic"):
        lightcone_projection(frames, Z, 1.0, **params)


def test_hybrid_physical_leaf_and_cartesian_shells():
    s = pynbody.new(gas=8)
    edge = L / 4 / 1.25
    s["pos"] = SimArray((np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) * edge / 2, "kpc")
    s["temp"] = SimArray(np.full(8, 3.0), "K")
    s["mass"] = SimArray(np.ones(8), "Msol")
    first = LeafGrid([0] * 3, [edge] * 3, min_depth=1, fields=("temp",), periodic=True)(s)
    orig = np.array(first["node_center"])
    second = grid(5.0, size=L / 4 / 1.75)
    second["temp"] = second.pop("values")
    result = lightcone_projection(
        {9: first, 8: second}, Z, 1.0, **{**CAM, "coordinates": "physical"}, field="temp", segments=True
    )
    np.testing.assert_allclose(result["integral"], 4 * L)
    np.testing.assert_allclose(result["shell_coverage"], 1)
    seg = result["segments"]
    np.testing.assert_array_equal(seg["tile"][:, 2], [0, 0, 1, 1, 2, 3])
    np.testing.assert_array_equal(seg["leaf"], [0, 1, 0, 1, -1, -1])
    assert (seg["cell"][:4] == -1).all()
    np.testing.assert_array_equal(first["node_center"], orig)


def test_missing_snapshots_and_missing_cells_are_not_imputed():
    cone = lightcone_projection({9: grid(3.0)}, Z, 1.0, **CAM)
    np.testing.assert_allclose(cone["coverage"], 0.5)
    np.testing.assert_allclose(cone["shell_coverage"][:, 0, 0], [1, 0])
    assert cone["reasons"] == (None, "missing")
    assert "segments" not in cone
    assert np.isnan(cone["shell_integral"][1]).all()
    np.testing.assert_allclose(cone["integral"], 1.5 * L)
    out = lightcone_projection({9: grid(np.nan), 8: None}, Z, 1.0, **CAM, segments=True)
    assert np.isnan(out["integral"]).all() and not out["segments"]["valid"].any()
    assert not out["coverage"].any()
    no_data = lightcone_projection({}, Z, 1.0, **CAM, field_unit="K", segments=True)
    assert np.isnan(no_data["integral"]).all() and len(no_data["segments"]["near"]) == 0
    with pytest.raises(ValueError, match="unit"):
        lightcone_projection({}, Z, 1.0, **CAM)


def test_nonperiodic_cutout_has_partial_path_real_cell_order_and_units():
    g = grid(size=L * 0.5, periodic=False, order="yzx")
    g["edges"] = (*g["edges"][:2], SimArray([0.0, L / 8, L / 2], "kpc"))
    g["values"] = SimArray([[[1.0, 4.0]]], "K")
    out = lightcone_projection(
        {3: g}, {3: 0.0}, 1.0, **{**CAM, "normal": [1, 0, 0]}, segments=True, observer=[-L / 8, 0, 0]
    )
    np.testing.assert_allclose(out["coverage"], 0.5)
    np.testing.assert_array_equal(out["segments"]["cell"], [[0, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(out["segments"]["near"], [L / 8, L / 4])
    np.testing.assert_allclose(out["integral"], L / 8 * 13)


def test_detached_study_keeps_reasons_and_receipts(tmp_path):
    a, b, c = [Bin1D(name, edges=[-1000, 1000]) for name in "xyz"]
    with Database(tmp_path / "db") as db:
        tree = branch(db, tmp_path)
        table = tree.study(calculations={"cube": ParticleDeposit(a @ b @ c, periodic=True)}).run()
        ref = table.timeline.cell((93, 8), "cube").ref
        table.save(tmp_path / "table.json")
    source = StudyTable.load(tmp_path / "table.json")
    redshifts = {99: 0.0, 97: 0.0001, 96: 0.0002, 95: 0.0003, 93: 0.0004}
    result = lightcone_projection(source, redshifts, 0.0005, **CAM, label="cube", field="density")
    assert ref is not None and result["refs"][-1] == ref.as_dict()
    assert result["reasons"][1] == "unbound_catalogue"
    assert 0 < float(result["coverage"][0, 0]) < 1
    with pytest.raises(ValueError, match="label"):
        lightcone_projection(source, redshifts, 0.0005, **CAM)


@pytest.mark.parametrize(
    "changes",
    [
        {"fov": 0},
        {"fov": [1, 180]},
        {"resolution": 1.5},
        {"coordinates": "box"},
        {"path": "other"},
        {"redshift_edges": [0, 0.6, 0.9]},
        {"redshift_edges": [0, 0.1, 1]},
        {"segments": 1},
        {"north": [0, 0, 1]},
        {"observer": [0.0, 1.0]},
    ],
)
def test_invalid_parameters(changes):
    with pytest.raises(ValueError):
        lightcone_projection({9: grid(), 8: grid()}, Z, 1, **{**CAM, **changes})


@pytest.mark.parametrize("redshifts", [{}, {1: 0, 2: 0}, {1: -1}, {True: 0.1}, {2: np.nan}])
def test_invalid_shells(redshifts):
    with pytest.raises(ValueError):
        lightcone_shells(redshifts, 1.0, cosmology=COSMO)


def test_incompatible_fields():
    with pytest.raises(units.UnitsException):
        lightcone_projection({9: grid(), 8: grid(unit="s")}, Z, 1, **CAM)
