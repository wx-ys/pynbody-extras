"""Direct fields, replay and detached analysis of spin and chemical abundance."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import AbundanceGradientResult, Bin1D, CalculatorBase, ProfileData, ValueCodec
from pynbodyext.properties import AbundanceProfile, SpinProfile


@pytest.fixture
def sample():
    sim = pynbody.new(gas=6, star=1)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc a h^-1", "km s^-1", "Msol h^-1"
    gas = sim.gas
    gas["x"][:] = [0.5, 0.5, 1.2, 2.3, 2.4, 3.5]
    gas["vy"][:] = [1, -1, -3, 0, 0, 1]
    gas["vz"][:] = [0, 0, 0, 1, 1, 0]
    gas["mass"][:] = [2, 2, 1, 3, 1, 2]
    gas["O"] = np.array([0.01, 0.04, 0.02, 0.015, 0.01, 0.0])
    gas["H"] = np.full(6, 0.5)
    gas["O_II"] = 0.4 * gas["O"]
    gas["O_Ia"] = 0.1 * gas["O"]
    gas["sfr"] = SimArray([1, 2, 1, 1, 4, 1], "Msol yr^-1")
    sim.star["mass"][:] = 10
    return sim


def portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def shells(axis="rxy"):
    return Bin1D(axis, edges=[0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize("prop", ["r", "rxy"])
def test_spin_columns_share_the_current_selection_and_reference(sample, prop):
    axis = shells(prop)
    gas = axis(sample).gas
    spin = gas.queries.spin()
    other = axis.queries.spin(reference=[0, 0, -2])
    expected = SpinProfile([0, 0, 1], component=np.asarray(sample["mass"]) < 10, bins=axis)(sample)
    for key in ("count", "mass", "angle_deg", "retrograde_fraction"):
        np.testing.assert_allclose(gas[getattr(spin, key)], expected[key])
    for name in ("angular_momentum", "specific_angular_momentum"):
        for i, suffix in enumerate("xyz"):
            key = f"{name}_{suffix}"
            assert getattr(spin, key) == getattr(other, key)
            column = gas[getattr(spin, key)]
            assert column is gas[f"spin_{key}"]
            assert column.units == expected[name].units
            np.testing.assert_allclose(column, expected[name][:, i])
    np.testing.assert_allclose(gas[spin.angle_deg].in_units("deg"), [np.nan, 180, 90, 0, np.nan])
    np.testing.assert_allclose(gas[other.angle_deg], [np.nan, 0, 90, 180, np.nan])
    np.testing.assert_allclose(gas[other.retrograde_fraction], [0.5, 0, 0, 1, np.nan])
    assert gas[spin.mass] is gas[other.mass]


def test_spin_angle_after_archiving_only_the_three_vector_components(sample):
    axis = shells()
    gas = sample.gas
    keys = [f"spin_angular_momentum_{c}" for c in "xyz"]
    saved = portable(axis.with_active(keys)(gas))
    expected = [np.nan, 90, 180, 90, np.nan]
    direct = saved.profile.spin_angle(reference=(0, 1, 0))
    job = axis.profile.spin_angle(reference=(0, 1, 0))
    assert job.signature_key == axis.profile.post.spin_angle(reference=(0, 1, 0)).signature_key
    np.testing.assert_allclose(direct.in_units("deg"), expected)
    np.testing.assert_allclose(CalculatorBase.from_key(job.signature_key)(gas), expected)
    with pytest.raises(KeyError, match="spin_retrograde_fraction"):
        saved["spin_retrograde_fraction"]


def test_spin_reuses_native_components_and_accepts_mixed_display_units(sample, monkeypatch):
    from pynbodyext.calculate.bins._measurements import _spin

    original = _spin.measure
    calls = []

    def counted(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(_spin, "measure", counted)
    sample.gas["vy"][3:5] = 1
    grid = shells()(sample.gas)
    keys = [f"spin_angular_momentum_{c}" for c in "xyz"]
    columns = {key: grid[key] for key in keys}
    columns[keys[1]] = columns[keys[1]].in_units("Msol pc km s^-1")
    grid[grid.queries.spin().retrograde_fraction]
    angle = grid[grid.queries.spin().angle_deg]
    wrapped = ProfileData.from_columns(grid, columns)
    np.testing.assert_allclose(portable(wrapped).post.spin_angle(), angle)
    assert angle[2] == pytest.approx(45)
    assert len(calls) == 1


def test_abundance_columns_budget_and_one_group(sample, monkeypatch):
    from pynbodyext.calculate.bins._measurements import _abundance

    axis = shells()
    grid = axis(sample).gas
    options = {"weight_field": "sfr", "source_fields": ("O_II", "O_Ia"), "solar_ratio": 4.9e-4}
    ref = AbundanceProfile("O", "H", bins=axis, **options)(sample.gas)
    chem = axis.queries.abundance("O", "H", **options)
    original = _abundance.measure
    calls = []

    def counted(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(_abundance, "measure", counted)
    for name in (
        "count",
        "numerator_mass",
        "denominator_mass",
        "weight",
        "number_ratio",
        "log_abundance",
        "relative_abundance",
    ):
        np.testing.assert_allclose(grid[getattr(chem, name)], ref[name])
    for name in ("source_mass", "source_fraction"):
        for source in options["source_fields"]:
            np.testing.assert_allclose(grid[getattr(chem, name)[source]], ref[name][source])
    assert len(calls) == 1
    np.testing.assert_allclose(grid[chem.source_mass["O_II"]].in_units("Msol")[0], 0.16)
    np.testing.assert_allclose(grid[chem.number_ratio][0], 0.09 / 1.5 * 1.008 / 15.999)
    assert grid[chem.weight].units == ref["weight"].units
    plain = grid.queries.abundance("O", "H")
    assert grid[plain.number_ratio][0] != grid[chem.number_ratio][0]
    assert len(calls) == 2
    with pytest.raises(ValueError, match="solar_ratio"):
        grid[plain.relative_abundance]


def test_abundance_gradient_of_physical_midpoints_and_saved_replay(sample):
    axis = shells()
    gas = sample.gas
    chem = axis.queries.abundance("O", "H", solar_ratio=4.9e-4)
    saved = portable(axis.with_active([chem.log_abundance, chem.relative_abundance])(gas))
    log = np.asarray(saved[chem.log_abundance])
    limits = (1.0, 3.0)
    curve = axis[chem.log_abundance].profile
    task = curve.abundance_gradient(fit_range_kpc=limits)
    assert task.signature_key == curve.post.abundance_gradient(fit_range_kpc=limits).signature_key
    for result in (
        portable(CalculatorBase.from_key(task.signature_key)(gas)),
        saved[chem.log_abundance].profile.abundance_gradient(fit_range_kpc=limits),
        portable(saved[chem.relative_abundance].profile).post.abundance_gradient(fit_range_kpc=limits),
    ):
        assert result.fit_count == 2
        assert result.gradient_dex_per_kpc == pytest.approx((log[1] - log[0]) / 2)
    short = saved[chem.log_abundance].profile.post.abundance_gradient(fit_range_kpc=(4, 6))
    assert short.fit_count == 1 and np.isnan(short.gradient_dex_per_kpc)
    with pytest.raises(ValueError, match="log"):
        axis[chem.number_ratio].profile.post.abundance_gradient()(gas)


def test_partial_enrichment_budget_replays_a_single_named_channel(sample):
    axis = shells()
    chem = axis.queries.abundance("O", "H", atomic_masses=(16, 1), source_fields=("O_II", "O_Ia"))
    query = chem.source_fraction["O_Ia"]
    task = axis.with_active([query])
    saved = portable(CalculatorBase.from_key(task.signature_key)(sample.gas))
    np.testing.assert_allclose(saved[query], [0.1, 0.1, 0.1, np.nan, np.nan])
    assert saved[query].provenance["profile_definition"]["atomic_masses"] == (16, 1)
    with pytest.raises(KeyError):
        saved[chem.source_fraction["O_II"]]


def test_stellar_keys_validate_geometry_settings_and_budget(sample):
    axis = shells()
    wrong = Bin1D("x", edges=[0, 1], alias="r")
    assert "spin_angle_deg" in axis.queries.names()
    assert "spin_angle_deg" not in wrong.queries.names()
    assert "spin_angle" in dir(axis.profile.post)
    assert "spin_angle" not in dir(wrong.profile.post)
    assert get_type_hints(axis(sample).profile.spin_angle)["return"] is SimArray
    assert get_type_hints(ProfileData.abundance_gradient)["return"] is AbundanceGradientResult
    assert not wrong.queries.describe(axis.queries.abundance("O", "H").log_abundance)["available"]
    for queries in (axis.queries, axis(sample).queries):
        assert get_type_hints(queries.spin)["return"] is type(queries.spin())
        assert get_type_hints(queries.abundance)["return"] is type(queries.abundance("O", "H"))
    with pytest.raises(ValueError, match="vector"):
        axis.queries.spin([0, 0, 0])
    with pytest.raises(ValueError, match="atomic_masses"):
        axis.queries.abundance("oxygen", "H")
    with pytest.raises(ValueError, match="source_fields"):
        axis.queries.abundance("O", "H", source_fields=("O",))
    with pytest.raises(ValueError, match="solar_ratio"):
        axis.queries.abundance("O", "H", solar_ratio=0)
    sample.gas["O_II"][0] = 0.05
    query = axis.queries.abundance("O", "H", source_fields=("O_II", "O_Ia"))
    grid = axis(sample.gas)
    with pytest.raises(ValueError, match="exceed"):
        grid[query.number_ratio]
    sample.gas["O_II"][0] = 0.005
    assert np.isfinite(grid[query.source_fraction["O_II"]][0])


def test_gadget_gas_shell_momenta_and_abundance(subfind):
    gas = subfind.halos()[0].gas
    axis = Bin1D("r", nbins=5)
    grid = axis(gas)
    chem = grid.queries.abundance("O", "H")
    spin = grid.queries.spin()
    mass = np.asarray(gas["mass"], float) * gas["mass"].units.ratio("Msol", **gas.conversion_context())
    specific = np.asarray(gas["j"].in_units("kpc km s^-1"), float)
    for i in range(5):
        selected = grid.model.particle_bin == i
        if not selected.any():
            continue
        oxygen = np.dot(mass[selected], np.asarray(gas["O"])[selected])
        hydrogen = np.dot(mass[selected], np.asarray(gas["H"])[selected])
        assert grid[chem.number_ratio][i] == pytest.approx(oxygen / hydrogen * 1.008 / 15.999)
        expected = np.average(specific[selected, 2], weights=mass[selected])
        assert grid[spin.specific_angular_momentum_z][i] == pytest.approx(expected, rel=1e-5)
