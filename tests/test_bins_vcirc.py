"""Tests for the ``BinNDResult["vcirc"]`` derived circular-velocity profile.

``vcirc`` is a radial-only derived property: available on 1-D bins whose axis is
``r`` or ``rxy``.  It evaluates the gravitational acceleration at points on the
mid-plane circle of each bin radius and returns ``sqrt(|a| * R)`` in ``km s**-1``.

The acceleration comes from the compiled ``pynbodyext._native`` extension.  The
tests that compute ``vcirc`` skip when it is missing (as ``tests/test_gravity.py``
does); ``test_vcirc_without_native_extension_names_it`` runs everywhere.
"""

from __future__ import annotations

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinsArray


def point_mass_sim() -> pynbody.SimSnap:
    """A single central point mass (clean analytic |a| = G M / R**2)."""
    sim = pynbody.new(dm=1)
    sim["pos"] = SimArray(np.array([[0.0, 0.0, 0.0]]), units="kpc")
    sim["mass"] = SimArray(np.array([1e10]), units="Msol")
    sim["smooth"] = SimArray(np.array([0.0]), units="kpc")
    return sim


def test_vcirc_available_for_radial_axes_only():
    """``vcirc`` appears only on 1-D r/rxy profiles, not other axes."""
    require_native()
    sim = point_mass_sim()
    bins = Bin1D("rxy", vmin="1 kpc", vmax="3 kpc", nbins=2)(sim)

    assert "vcirc" in bins.queries.names(), "vcirc should be available on an rxy profile"
    assert isinstance(bins["vcirc"], BinsArray)

    sim2 = pynbody.new(dm=6)
    sim2["x"] = SimArray(np.linspace(-5, 5, 6), units="kpc")
    sim2["mass"] = SimArray(np.arange(6.0), units="Msol")
    sim2["smooth"] = SimArray(np.zeros(6), units="kpc")
    x_bins = Bin1D("x", vmin="-5 kpc", vmax="5 kpc", nbins=3)(sim2)

    assert "vcirc" not in x_bins.queries.names(), "vcirc should not be available on an x profile"


@pytest.mark.parametrize("nbins", [2, 4])
def test_vcirc_matches_analytic_point_mass(nbins):
    """For a central point mass, vcirc(R) = sqrt(G M / R) (km s**-1)."""
    require_native()
    sim = point_mass_sim()
    bins = Bin1D("rxy", vmin="1 kpc", vmax="3 kpc", nbins=nbins)(sim)
    vcirc = bins["vcirc"]

    assert vcirc.units == units.Unit("km s^-1")

    G = float(units.G.in_units("kpc Msol**-1 km**2 s**-2"))
    R = np.asarray(bins.centers)  # kpc
    M = 1e10  # Msol
    expected = np.sqrt(G * M / R)  # km s**-1
    np.testing.assert_allclose(np.asarray(vcirc), expected, rtol=1e-6)


def test_vcirc_keeps_plummer_softening_for_compact_nodes():
    """The central cluster subtends a tiny angle but still has a softened field."""
    require_native()
    sim = pynbody.new(dm=16)
    points = np.zeros((len(sim), 3))
    points[:, 2] = np.repeat([-1e-7, 1e-7], 8)
    sim["pos"] = SimArray(points, "kpc")
    sim["mass"] = SimArray(np.full(len(sim), 1e10 / len(sim)), "Msol")
    sim["smooth"] = SimArray(np.full(len(sim), 1000.0), "pc")
    bins = Bin1D("rxy", vmin="2.8 kpc", vmax="3.8 kpc", nbins=5)(sim)
    radius = np.asarray(bins.centers)
    gm = units.G.in_units("kpc km^2 s^-2 Msol^-1") * 1e10
    expected = np.sqrt(gm * radius**2 / (radius**2 + 1.0 + 1e-14) ** 1.5)
    np.testing.assert_allclose(np.asarray(bins["vcirc"]), expected, rtol=2e-12)


def test_vcirc_without_native_extension_names_it(monkeypatch):
    """Without the extension, ``vcirc`` stays listed but raises a clear ImportError.

    BUG-0003: the call used to fail with ``cannot import name 'KernelKind'``.
    The flag is patched so this path is tested on every machine.
    """
    from pynbodyext.util import deps

    monkeypatch.setattr(deps, "GRAVITY_NATIVE_AVAILABLE", False)
    sim = point_mass_sim()
    bins = Bin1D("rxy", vmin="1 kpc", vmax="3 kpc", nbins=2)(sim)

    assert "vcirc" in bins.queries.names()
    with pytest.raises(ImportError, match=r"pynbodyext\._native") as excinfo:
        bins["vcirc"]
    assert excinfo.value.name == "pynbodyext._native"
    # BUG-0005: the message carries the reason from util.deps.
    assert deps.native_unavailable_reason() in str(excinfo.value)
