"""End-to-end public population workflows."""

import math

import numpy as np
import pynbody
import pytest
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import (
    AbundanceProfile,
    EllipsoidProfile,
    KappaCo,
    ParamSum,
    mass_function,
    match_controls,
    neighbour_environment,
    stack_profiles,
    stratified_sample,
)


def test_match_and_recover_counts_after_a_study_roundtrip(tmp_path):
    with Database(tmp_path / "db") as db:
        roots = [
            db.register(write_snapshot(tmp_path / f"snap_{i}"), simulation="box", snapshot=str(i)) for i in range(4)
        ]
        db.study(objects=roots, calculations={"M": ParamSum("mass")}).run().save(tmp_path / "study.json")
    table = StudyTable.load(tmp_path / "study.json")
    mass = table.column("M")
    sample = stratified_sample(mass, [1, 11, 100], per_bin=2, seed=25, ids=table.objects)
    result = mass_function(mass[sample.indices], [0, 2], weights=sample.weights, volume_mpc3=2.0)
    np.testing.assert_allclose(result.density, [1])
    matches = match_controls(table, sample.indices, np.arange(4), scales={"M": 1}, count=3)
    env = neighbour_environment(np.zeros((4, 3)), mass, boxsize=10, radius=1, targets=sample.indices, ids=table.objects)
    assert env.targets == sample.ids
    for target in env.targets:
        assert {p.control for p in matches if p.target == target} == set(table.objects) - {target}
    np.testing.assert_array_equal(env.count, [3, 3])


def test_compare_gas_profiles_at_common_fractional_radii():
    profiles = []
    for scale in (10, 20):
        sim = pynbody.new(gas=2)
        sim["pos"].units, sim["mass"].units = "kpc", "Msol"
        sim["x"][:] = [0.2 * scale, 0.8 * scale]
        sim["mass"][:] = [3, 1]
        sim["O"] = np.array([0.01, 0.0])
        sim["H"] = np.array([0.75, 0.75])
        bins = Bin1D("r", edges=[0, scale / 2, scale])
        profiles.append(AbundanceProfile("O", "H", bins=bins)(sim))
    ratios = stack_profiles(profiles, "number_ratio", scales_kpc=[10, 20], percentiles=[50])
    np.testing.assert_allclose(ratios.edges, [0, 0.5, 1])
    np.testing.assert_allclose(ratios.values, [[0.01 / 0.75 * 1.008 / 15.999, 0]], rtol=2e-14)
    dex = stack_profiles(profiles, "log_abundance", scales_kpc=[10, 20])
    np.testing.assert_array_equal(ratios.counts, [2, 2])
    np.testing.assert_array_equal(dex.counts, [2, 0])


def test_stacking_rejects_incompatible_measurements_with_identical_bin_edges():
    sim = pynbody.new(gas=3)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["pos"][:] = np.diag([1, 0.75, 0.5])
    sim["mass"][:] = 1
    for key, value in (("O", 0.01), ("H", 0.7), ("Fe", 0.001)):
        sim[key] = np.full(3, value)
    bins = Bin1D("r", edges=[0, 2])
    oxygen = AbundanceProfile("O", "H", bins=bins, solar_ratio=0.001)(sim)
    for other in (
        AbundanceProfile("O", "H", bins=Bin1D("rxy", edges=[0, 2]), solar_ratio=0.001),
        AbundanceProfile("Fe", "H", bins=bins, solar_ratio=0.001),
        AbundanceProfile("O", "H", bins=bins, solar_ratio=0.0005),
        AbundanceProfile("O", "H", bins=bins, solar_ratio=0.001, weight_field="H"),
    ):
        with pytest.raises(ValueError, match="definition"):
            stack_profiles([oxygen, other(sim)], "relative_abundance")
    shapes = [EllipsoidProfile(bins, shell=mode, min_particles=3)(sim) for mode in ("major", "volume")]
    with pytest.raises(ValueError, match="definition"):
        stack_profiles(shapes, "c_over_a")


def test_gadget_halo_shape_and_kinetic_support_against_direct_moments(subfind):
    # Transform an independent copy so both methods use the exact same frame.
    stars = subfind.halos()[0].star
    x = np.array(stars["pos"].in_units("kpc"), dtype=float)
    v = np.array(stars["vel"].in_units("km s^-1"), dtype=float)
    m = np.array(stars["mass"].in_units("Msol"), dtype=float)
    x -= np.average(x, axis=0, weights=m)
    v -= np.average(v, axis=0, weights=m)
    axis = np.sum(np.cross(x, v) * m[:, None], axis=0)
    axis /= np.linalg.norm(axis)
    sim = pynbody.new(star=len(m))
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:], sim["vel"][:], sim["mass"][:] = x, v, m

    # Specific axial angular momentum divided by distance to the axis.
    prograde = math.fsum(
        mass * max(0, np.dot(axis, np.cross(r, u)) / math.dist(r, np.dot(axis, r) * axis)) ** 2
        for mass, r, u in zip(m, x, v, strict=True)
    )
    total = math.fsum(mass * np.dot(u, u) for mass, u in zip(m, v, strict=True))
    assert KappaCo(reference=axis)(sim) == pytest.approx(prograde / total, rel=1e-13, abs=0)

    # Cover every particle so that the tensor and the iterative fit have identical membership.
    radius = 20 * np.max(np.linalg.norm(x, axis=1))
    fit = EllipsoidProfile(Bin1D("r", edges=[0, radius]))(sim)
    assert fit["count"][0] == len(m) and fit["converged"][0]
    eigenvalues = np.linalg.eigvalsh(np.einsum("ij,ik,i->jk", x, x, m))[::-1]
    expected = np.sqrt(eigenvalues[1:] / eigenvalues[0])
    np.testing.assert_allclose([fit["b_over_a"][0], fit["c_over_a"][0]], expected, rtol=1e-12)


def test_gadget_sample_weights_recover_full_mass_histogram(subfind):
    mass = subfind.halos().get_properties_all_halos()["Mass"].in_units("Msol")
    log_m = np.log10(np.asarray(mass))
    edges = np.arange(6, 17.5, 0.25)
    draw = stratified_sample(log_m, edges, per_bin=30, seed=1)
    result = mass_function(mass[draw.indices], edges, volume_mpc3=1, weights=draw.weights)
    assert len(draw.indices) < len(mass)
    np.testing.assert_allclose(result.density * np.diff(edges), np.histogram(log_m, edges)[0], rtol=2e-15)
