"""Classify one analytic periodic box using a single mass-weighted velocity deposit."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import GridSample, ParticleDeposit, TidalAnisotropy, TWeb, VWeb, sample_grid

SIDE = 16000.0  # physical kpc
CELLS = 16
H0 = 70.0  # km/s/Mpc


def periodic_box():
    """Match density and velocity modes so their two tensors agree analytically."""
    indices = np.indices((CELLS,) * 3).reshape(3, -1).T
    phase = 2 * np.pi * indices / CELLS
    amplitude = np.array([0.24, 0.18, 0.14])
    k = 2 * np.pi / SIDE
    sim = pynbody.new(dm=len(indices))
    sim["pos"] = SimArray((indices + 0.5) * SIDE / CELLS, "kpc")
    sim["mass"] = SimArray(1e10 * (1 + np.cos(phase) @ amplitude), "Msol")
    sim["vel"] = SimArray(-(H0 / 1000) * np.sin(phase) * amplitude / k, "km s^-1")
    return sim


def recipe():
    """Use the denominator and the mean of the same deposit for the two fields."""
    x, y, z = [Bin1D(axis, 0, SIDE, CELLS, units="kpc") for axis in "xyz"]
    deposit = ParticleDeposit(x @ y @ z, "vel", weight_field="mass", periodic=True)
    params = {"full_box_size": SIDE, "smoothing": "1 Mpc", "threshold": 0.1}
    tide = TWeb(source=deposit, field="weight", return_eigenvectors=True, **params)
    shear = VWeb(source=deposit, hubble=H0, **params)
    at_halo = GridSample([[500, 500, 8500]], "web_type", method="ngp", source=tide)
    return Pipeline({"tide": tide, "shear": shear, "anisotropy": TidalAnisotropy(source=tide), "type": at_halo})


def main():
    """Replay the plan and compare the environment and spin at a filament cell."""
    plan = CalculatorBase.from_key(recipe().signature_key)
    fields = plan(periodic_box())
    t, v = fields["tide"], fields["shear"]
    np.testing.assert_allclose(t["eigenvalues"], v["eigenvalues"], atol=1e-14)
    np.testing.assert_array_equal(t["web_type"], v["web_type"])
    counts = np.bincount(t["web_type"].ravel(), minlength=4)
    print("Cells in voids, sheets, filaments and knots", counts)
    assert np.all(counts > 0) and fields["type"][0] == 2

    # Eigenvectors are columns. The least compressed direction is the
    # filament axis. Its sign is arbitrary, so compare absolute cosines.
    point = [[500, 500, 8500]]
    axis = np.asarray(sample_grid(t, point, "eigenvectors", method="ngp"))[0, :, 2]
    spin = np.array([0.0, 0.0, 1.0])
    alpha = sample_grid(fields["anisotropy"], point, "alpha", method="ngp")
    print(f"Filament cell, alpha = {float(alpha[0]):.5f}, |cos(theta)| = {abs(axis @ spin):.5f}")
    np.testing.assert_allclose(abs(axis @ spin), 1.0)


if __name__ == "__main__":
    main()
