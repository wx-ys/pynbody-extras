"""Disjoint focal-length selection and validation windows in a known separable field."""

from copy import deepcopy

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import ValueCodec


def test_known_focus_beats_mismatched_cuts_and_validation_never_reselects():
    m = p.isochrone_potential(1e11, 3, vertical_scale=1)
    t = m.integrate(
        [[5, 0, 1], [6, 0, -2]], [[30, 110, 25], [-10, -80, 45]], dt=2, steps=1024, method="dop853", rtol=1e-11
    )
    lengths = SimArray([500, 2000, 4000], "pc")
    scan = p.scan_focal_lengths(m, t, lengths, max_defect=1.0)
    assert scan.valid.all() and scan.scatter.shape == (2, 4, 2)
    assert scan.coverage.min() == 1 and (scan.excursions > 0).all()
    np.testing.assert_allclose(scan.candidates[1:], [0.5, 2, 4])
    np.testing.assert_array_equal(scan.choice, [0, 0])
    assert scan.scatter[:, 0, :].max() < 1e-8
    assert scan.scatter[:, 1:, :].min() > 1e-6
    reference = p.orbital_actions(m, t.position[0], t.velocity[0])
    np.testing.assert_allclose(scan.mean_actions[:, 0, 1], reference.actions, rtol=1e-8)
    codec = ValueCodec(portable_only=True)
    assert isinstance(codec.decode(codec.encode(scan)), p.FocalScan)
    t2 = deepcopy(t)
    t2["velocity"][600:, 0] *= 0.95
    different = p.scan_focal_lengths(m, t2, lengths, max_defect=1.0)
    np.testing.assert_array_equal(different.choice, scan.choice)
    np.testing.assert_array_equal(different.scatter[:, :, 0], scan.scatter[:, :, 0])
    assert different.reason[0] == 1 and different.valid[1]


def test_focal_scan_checks_derivatives_separately_and_retains_meridional_motion():
    m = p.isochrone_potential(1e11, 3, vertical_scale=1)
    t = m.integrate(
        [[5, 0, 1], [6, 0, 0]], [[30, -110, 25], [30, 0, 90]], dt=2, steps=1024, method="dop853", rtol=1e-11
    )
    scan = p.scan_focal_lengths(m, t, [0.5], max_defect=1.0)
    assert scan.lz_drift[1] == 0
    assert scan.valid.all() and np.all(scan.choice == 0)
    assert scan.frequency_coverage.shape == (2, 2, 2, 3)
    assert scan.frequency_coverage[0].min() == 1
    assert scan.frequency_coverage[1, 0, :, ::2].min() == 1
    assert scan.frequency_coverage[1, 0, :, 1].max() == 0
    assert np.isnan(scan.mean_frequencies[1, 0, :, 1]).all()
    assert np.isnan(scan.frequency_scatter[1, 0, :, 1]).all()
    assert np.isnan(scan.frequency_scatter[1, 1]).all()
    assert scan.frequency_scatter[0, 0].max() < 1e-7
    for k, indices in enumerate(np.split(scan.indices, 2)):
        direct = p.orbital_actions(
            m, t.position[indices, 0], t.velocity[indices, 0], method="staeckel", focal_length=0.5, max_defect=1.0
        )
        rate = np.asarray(direct.frequencies)
        np.testing.assert_allclose(scan.mean_frequencies[0, 1, k], rate.mean(axis=0))
        np.testing.assert_allclose(scan.frequency_scatter[0, 1, k], rate.std(axis=0) / np.abs(rate.mean(axis=0)))
    assert np.all(scan.mean_frequencies[0, :, :, 1] < 0)
    codec = ValueCodec(portable_only=True)
    copy = codec.decode(codec.encode(scan))
    np.testing.assert_array_equal(copy.frequency_scatter, scan.frequency_scatter)
    assert copy.mean_frequencies.units == scan.mean_frequencies.units


def test_no_vertical_excursion_wrong_model_and_invalid_sampling():
    m = p.isochrone_potential(1e11, 3, vertical_scale=1.0)
    t = m.integrate([5, 0, 0], [20, 120, 0], dt=1, steps=512, method="dop853", rtol=1e-10)
    scan = p.scan_focal_lengths(m, t, [0.1])
    assert not scan.valid[0] and scan.reasons[scan.reason[0]] == "insufficient_excursion"
    mismatch = p.scan_focal_lengths(p.isochrone_potential(1e11, 3, vertical_scale=0.5), t, [1])
    assert not mismatch.valid[0] and mismatch.model_mismatch[0] > 0.01
    for kw in ({"samples": 33}, {"min_coverage": 0.4}, {"max_drift": 1}):
        with pytest.raises(ValueError):
            p.scan_focal_lengths(m, t, [2], **kw)
    with pytest.raises(ValueError, match="increasing"):
        p.scan_focal_lengths(m, t, [2, 1])
    with pytest.raises(ValueError, match="flattened"):
        p.scan_focal_lengths(p.isochrone_potential(1e11, 3), t, [1])
