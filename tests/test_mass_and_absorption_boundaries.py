"""Independent physical sums, membership decisions and threshold controls."""

import math

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_clump_catalogue import grid
from test_planar_transport import wind as wind
from test_radial_transport import particles as particles

from pynbodyext import properties as p
from pynbodyext.calculate import CalculatorBase


def test_equal_time_stars_reach_half_the_total_in_both_orders():
    sim = pynbody.new(star=4)
    sim.properties["h"] = 0.7
    sim["pos"].units = "kpc"
    sim["mass"] = SimArray(np.ones(4), "Msol")
    sim["tform"] = SimArray([0.1, 0.1, 0.1, 0.9], "Gyr")
    history = p.StarFormationHistory([0.0, 0.5, 1.0], now="1 Gyr")
    for weights in ([1, 6, 11, 18], [11, 6, 1, 18]):
        sim["massform"] = SimArray(np.array(weights, float) * 1.0e6, "Msol h^-1")
        for calc in (history, CalculatorBase.from_key(history.signature_key)):
            result = calc(sim)
            assert result["t50"] == pytest.approx(0.1)
            assert result["cumulative_fraction"][0] == 0.5
            np.testing.assert_allclose(result["formed_mass"], [18.0e6 / 0.7] * 2)


def test_particle_catalogue_cut_uses_the_same_authoritative_mass_in_any_order():
    weights = np.repeat([1.0, 0.1], 32)
    total = math.fsum(weights)
    sim = pynbody.new(gas=len(weights))
    sim["pos"].units = "kpc"
    sim["x"][:] = np.arange(len(weights)) / 128
    sim["rho"] = SimArray(np.ones(len(weights)), "Msol kpc^-3")
    source = p.ParticleClumps("1 kpc", min_particles=1)
    for ordered in (weights, weights[::-1], np.tile([1.0, 0.1], 32)):
        sim["mass"] = SimArray(ordered.copy(), "Msol")
        groups = source(sim.gas)
        assert groups["mass"][0] == total
        np.testing.assert_array_equal(groups["labels"], 1)
        for cut, expected in ((total, 1), (np.nextafter(total, np.inf), 0)):
            result = p.ClumpCatalogue(source=source, min_mass=cut)(sim.gas)
            assert result["mass"][0] == total and result["selected_count"] == expected


@pytest.mark.parametrize("read", ["tree", "catalogue"])
def test_missing_structural_labels_never_select_cells(read):
    mesh = grid()
    for reverse in (False, True):
        groups = p.grid_clumps(mesh, [1, 7])
        labels = groups["labels"]
        groups["labels"] = np.ma.array(labels[..., ::-1, :] if reverse else labels, mask=True)
        with pytest.raises(ValueError, match="label"):
            if read == "tree":
                p.clump_tree(groups)
            else:
                p.grid_clump_catalogue(groups, mesh)


@pytest.mark.parametrize("name", ["parent", "level", "labels", "count"])
def test_masked_hierarchy_fields_are_not_integer_evidence(name):
    mesh = grid()
    groups = p.grid_clumps(mesh, [1, 7])
    groups[name] = np.ma.array(groups[name], mask=True)
    if name != "count":
        with pytest.raises(ValueError, match=name):
            p.clump_tree(groups)
    with pytest.raises(ValueError, match=name):
        p.grid_clump_catalogue(groups, mesh)


@pytest.mark.parametrize("direction", ["radial", "planar"])
def test_metal_budget_cannot_exceed_the_parent_mass(direction, request):
    if direction == "radial":
        gas = request.getfixturevalue("particles").gas
        calc = p.RadialTransport([0.5, 2.0], metal_mass_field="metals")
    else:
        gas = request.getfixturevalue("wind").gas
        calc = p.PlanarTransport([0.5, 2.0], metal_mass_field="metals")
    gas["metals"] = gas["mass"].in_units("kg")
    data = calc(gas)
    np.testing.assert_allclose(data["metal_mass_flux"], data["mass_flux"])
    gas["metals"][1] *= 1.5
    with pytest.raises(ValueError, match="metal_mass_field"):
        calc(gas)
    gas["mass"][1] = 0
    with pytest.raises(ValueError, match="metal_mass_field"):
        calc(gas)


@pytest.mark.parametrize("flux", [0.49, 0.5, 0.51])
def test_first_absorption_crossing_survives_an_empty_interval_and_channel_split(flux):
    rest = 1215.0
    full = p.absorption_line([rest, rest + 1, rest + 10, rest + 29], [flux, 1, 0.5], rest_wavelength=rest)
    for split in range(11, 29):
        edges = [rest, rest + 1, rest + 10, rest + split, rest + 29]
        divided = p.absorption_line(edges, [flux, 1, 0.5, 0.5], rest_wavelength=rest)
        for name in ("rest_ew", "velocity_percentiles", "dv90"):
            np.testing.assert_allclose(divided[name], full[name], rtol=3e-13)
    first = full["velocity_percentiles"][0]
    if flux == 0.5:
        assert first == pytest.approx(299792.458 / rest)
    elif flux < 0.5:
        assert first < 299792.458 / rest
    else:
        assert first > 10 * 299792.458 / rest


def test_wide_channel_uses_the_declared_linear_velocity_coordinate():
    observed = p.absorption_line([1500, 2600], [0.6], rest_wavelength=1000, redshift=1)
    crossings = 1500 + 1100 * np.array([0.05, 0.50, 0.95])
    np.testing.assert_allclose(observed["velocity_percentiles"], (crossings / 2000 - 1) * 299792.458)
