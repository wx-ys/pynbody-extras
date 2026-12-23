"""Check the physical equivalences and executable reductions from the blind exercises."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins.statistics import weighted_percentiles
from pynbodyext.properties import FreeFallProfile, RotationCurve, VelocityAnisotropy, clump_tree


def check_registered_alternatives():
    sim = pynbody.new(gas=5, star=1)
    sim["pos"].units = "kpc"
    sim["vel"].units = "km s^-1"
    sim["x"][:] = [0.2, 0.4, 0.8, 1.2, 1.6, 0.1]
    sim["vx"][:] = [1, 2, 4, 3, 3, 4]
    sim["vy"][:] = [0, 1, 2, 1, 0, 1]
    sim["mass"] = SimArray([1.0, 2.0, 4.0, 1.0, 1.0, 3.0], "Msol")
    sim.gas["tcool"] = SimArray([1.0, 2.0, 3.0, 4.0, 5.0], "Gyr")
    sim.gas["temp"] = SimArray([100.0, 200.0, 300.0, 400.0, 500.0], "K")
    edges = [0, 1, 2]
    bins = Bin1D("r", edges=edges)
    grid = Bin1D("r", edges=edges, include_rightmost=False)(sim)

    beta = VelocityAnisotropy(bins)(sim)["beta"]
    np.testing.assert_allclose(beta, grid["beta"])
    assert np.isfinite(beta[0]) and np.isnan(beta[1])

    cooling = FreeFallProfile(radial_edges=edges, cooling_time_field="tcool")(sim)
    query = grid.queries.free_fall(cooling_time_field="tcool")
    np.testing.assert_allclose(cooling["mean_cooling_to_free_fall"], grid[query.mean_cooling_to_free_fall])
    assert not np.allclose(grid[query.mean_cooling_to_free_fall], grid[query.ratio_of_means])

    gas = bins(sim.gas)
    median = weighted_percentiles(sim.gas["temp"][:3], sim.gas["mass"][:3], 50, method="inverted_cdf")
    np.testing.assert_allclose(gas["temp.icdf50@mass"], [median, 400])
    assert median == 300 and gas["temp.median@mass"][0] != median

    speed = RotationCurve(bins, method="spherical")(sim)["v_circ"]
    np.testing.assert_allclose(speed, grid[grid.queries.rotation_curve().v_circ])


def child_mass_fraction_before(groups, parent, cell_mass):
    tree = clump_tree(groups)
    inside = tree.mask(parent)
    mass = np.asarray(cell_mass, dtype=float)
    if mass.shape != inside.shape:
        raise ValueError("Mass and mask shapes must match")
    total = mass[inside].sum()
    if total == 0:
        return np.nan
    covered = np.zeros_like(inside, dtype=bool)
    for child in tree.children(parent):
        covered |= tree.mask(child)
    return mass[inside & covered].sum() / total


def child_mass_fraction_after(groups, parent, cell_mass):
    tree = clump_tree(groups)
    mask = tree.mask(parent)
    mass = np.asarray(cell_mass, dtype=float)
    if mass.shape != mask.shape:
        raise ValueError("Cell masses must match the grid shape")
    total = mass[mask].sum()
    if total == 0:
        return np.nan
    covered = np.zeros_like(mask, dtype=bool)
    for child in tree.children(parent):
        covered |= tree.mask(child)
    return mass[mask & covered].sum() / total


def check_reduction(reduce):
    groups = {
        "labels": [[1, 1, 1, 1, 0], [2, 2, 3, 0, 0], [0, 4, 0, 0, 0]],
        "level": [0, 1, 1, 2],
        "parent": [0, 1, 1, 2],
    }
    masses = [1.0, 2.0, 3.0, 4.0, 100.0]
    np.testing.assert_allclose(reduce(groups, 1, masses), 0.6)
    np.testing.assert_allclose(reduce(groups, 2, masses), 2 / 3)
    assert reduce(groups, 3, masses) == 0
    assert np.isnan(reduce(groups, 1, np.zeros(5)))
    with np.testing.assert_raises(ValueError):
        reduce(groups, 1, masses[:-1])


if __name__ == "__main__":
    check_registered_alternatives()
    for reducer in (child_mass_fraction_before, child_mass_fraction_after):
        check_reduction(reducer)
    print("Four registered alternatives and both generated reductions passed.")
