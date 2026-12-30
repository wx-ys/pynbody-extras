"""Independent physical checks for conservative fields and force-error budgets."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.kernels.orbit_units import ACCELERATION, ENERGY, GRAVITY


def plummer(points, scale=1.0, mass=1e10):
    q = np.asarray(points)
    d = scale**2 + np.sum(q**2, axis=-1)
    phi = -GRAVITY * mass / np.sqrt(d)
    return phi, q * (phi / d)[..., None]


def monopole():
    return PotentialModel(
        gravity=GRAVITY,
        components=(
            {
                "kind": "scf",
                "basis": "plummer",
                "mass": 1e10,
                "count": 10,
                "scale_radius": 1.0,
                "symmetry": "none",
                "coefficients": np.array([[1e10]]),
            },
        ),
    )


def ring(r=1.0, z=0.0, size=32, offset=0.23):
    phi = (np.arange(size) + offset) * 2 * np.pi / size
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), np.full(size, z)))


def test_hessian_and_poisson_follow_the_same_potential_at_core_axis_and_far_field():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    q = np.array([[0, 0, 0], [0, 0, 1], [1, 2, -1], [30, 40, 5]])
    rr = (1 + np.sum(q**2, axis=1))[:, None, None]
    expected = GRAVITY * 1e10 * (np.eye(3) - 3 * q[:, :, None] * q[:, None, :] / rr) * rr**-1.5
    actual = model.hessian(SimArray(q * 1e3, "pc"), step="0.5 pc")
    np.testing.assert_allclose(actual.in_units("km^2 s^-2 kpc^-2"), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(model.tidal_tensor(q[1], step=5e-4), -actual[1])
    assert model.hessian(q[None], step=5e-4).shape == (1, 4, 3, 3)
    density = 3e10 / (4 * np.pi) * rr[:, 0, 0] ** -2.5
    phi, a = plummer(q)
    ref = (SimArray(phi * 1e6, "m^2 s^-2"), SimArray(a, ACCELERATION), SimArray(density, "Msol kpc^-3"), expected)
    report = potential_quality(
        model, q, ref, step=0.0005, limits={"force": 1e-10, "density": 1e-5, "tidal": 1e-8, "mass": 1e-12}
    )
    assert report["passed"]
    sample = report["regions"]["targets"]
    assert sample["zero_force"] == 1 and sample["on_axis"] == 2
    assert sample["direction"]["count"] == 3
    assert sample["relative"]["count"] == 3
    assert report["asymptotic_mass"] == pytest.approx(1e10)
    assert report["poisson"]["negative"] == 0
    assert report["poisson"]["count"] == 4


def test_small_bar_lost_despite_accurate_vector_forces_and_zero_tangent_control():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    q = ring()
    phi, a = plummer(q)
    control = potential_quality(model, q, (phi, a), limits={"tangential": 1e-10})
    region = control["regions"]["targets"]
    assert control["passed"] and region["tangential_zero"]
    assert region["m2_phase"]["count"] == 0
    angle = np.arctan2(q[:, 1], q[:, 0])
    # Gradient along the ring of a small cosine perturbation.
    eps = 1e-4
    perturb = eps * np.linalg.norm(a, axis=1) * np.sin(2 * (angle - 0.3))
    a[:, :2] += perturb[:, None] * np.stack((-q[:, 1], q[:, 0]), axis=1)
    report = potential_quality(model, q, (phi, a), limits={"force": 0.01, "tangential": 0.2, "m2": 0.2})
    region = report["regions"]["targets"]
    assert not report["passed"] and not region["tangential_zero"]
    assert region["force"]["max"] < 0.001
    assert region["m2"]["p95"] == pytest.approx(1.0)
    assert region["tangential"]["p95"] > 1
    assert region["torque_absolute"]["p95"] > 0
    assert region["m2_phase"]["count"] == 0


def test_check_all_regions_and_undefined_angles_without_silent_success():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    q = np.vstack((ring(), [[0.1, 0, 0]]))
    phi, a = plummer(q)
    a[-1] *= -1
    report = potential_quality(model, {"disk": q[:-1], "core": q[-1:]}, (phi, a), limits={"direction": 5})
    assert report["regions"]["core"]["direction"]["p95"] == pytest.approx(180)
    assert not report["passed"]
    assert not potential_quality(model, q[0], plummer(q[:1]), limits={"m2": 0.2})["passed"]
    with pytest.raises(ValueError, match="reference"):
        potential_quality(model, q, (phi, a[:1]))
    with pytest.raises(ValueError):
        potential_quality(model, q, (SimArray(phi, ENERGY), SimArray(a, "kpc")))
    with pytest.raises(ValueError, match="limit"):
        potential_quality(model, q, (phi, a), limits={"misprint": 0.1})


def test_cusp_centre_and_unresolved_derivative_steps_are_explicit():
    model = monopole()
    model.components[0]["basis"] = "hernquist"
    with pytest.raises(ValueError, match="cusp"):
        model.hessian([0, 0, 0], step=0.0001)
    with pytest.raises(ValueError, match="step"):
        model.hessian([1e6, 0, 0], step=1e-30)
    with pytest.raises(ValueError, match="step"):
        model.hessian([1, 0, 0], step=0)


def test_axis_keeps_vertical_force_and_zero_axial_torque_without_an_azimuth():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    q = np.array([[0, 0, 0.01], [0, 0, 1]])
    phi, a = plummer(q)
    report = potential_quality(model, q, (phi, a), limits={"vertical": 1e-10, "torque_absolute": 1e-10})
    group = report["regions"]["targets"]
    assert report["passed"]
    assert group["vertical"]["count"] == group["torque"]["count"] == 2
    assert group["radial"]["count"] == group["tangential"]["count"] == 0
    assert group["torque_absolute"]["max"] == 0.0
    a[1, 2] *= -1
    wrong = potential_quality(model, q, (phi, a), limits={"vertical": 0.4})
    assert not wrong["passed"] and wrong["regions"]["targets"]["vertical"]["p95"] > 2


def test_angular_floor_matches_real_least_squares_on_even_and_odd_rings():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    # An m=2 gradient with a nonzero residual in its own band.
    c = np.zeros((1, 9))
    c[0, 0], c[0, 7] = 1e10, 2e7
    model.components[0]["coefficients"] = c
    samples = [ring(0.8, size=12, offset=0.37), ring(2.0, size=15, offset=0.53)]
    errors = []
    reference = []
    for points in samples:
        a = np.arctan2(points[:, 1], points[:, 0])
        direction = np.column_stack((-np.sin(a), np.cos(a), np.zeros_like(a)))
        # Include a mean, an even-ring Nyquist term and power at m=2,4.
        tangent = 0.2 + np.sin(2 * a) + 2 * np.cos(4 * a) + np.sin(6 * a)
        reference.append(tangent[:, None] * direction)
        row = [np.sum(tangent**2)]
        for m in range(1, 6):
            phase = a[:, None] * np.arange(1, m + 1)
            design = np.column_stack((np.cos(phase), np.sin(phase)))
            coeff = np.linalg.lstsq(design, tangent, rcond=None)[0]
            row.append(np.sum((tangent - design @ coeff) ** 2))
        errors.append(row)
    q = np.vstack(samples)
    order = np.random.default_rng(17).permutation(len(q))
    report = potential_quality(model, q[order], (np.zeros(len(q)), np.vstack(reference)[order]))
    band = report["regions"]["targets"]["angular_resolution"]
    assert band["rings"] == 2 and band["count"] == len(q)
    assert band["mmax"] == 2
    expected = np.sqrt(np.sum(errors, axis=0) / len(q))
    np.testing.assert_allclose(band["minimum_rms_by_m"], expected, rtol=1e-12)
    assert band["minimum_rms"] == pytest.approx(expected[2])
    assert band["reference_rms"] == pytest.approx(expected[0])
    assert band["residual_rms"] ** 2 == pytest.approx(band["in_band_rms"] ** 2 + expected[2] ** 2)
    assert band["leakage_rms"] < 1e-10


def test_angular_resolution_skips_incomplete_rings_and_withholds_unresolved_orders():
    from pynbodyext.analysis.potential_quality import potential_quality

    model = monopole()
    q = ring(size=9)
    c = np.zeros((1, 36))
    c[0, 0] = 1e10
    model.components[0]["coefficients"] = c
    group = potential_quality(model, q, plummer)["regions"]["targets"]
    band = group["angular_resolution"]
    assert group["aliasing_risk"] and band["mmax"] == 5
    assert len(band["minimum_rms_by_m"]) == 5
    assert band["minimum_rms"] is band["in_band_rms"] is band["leakage_rms"] is None
    partial = potential_quality(model, q[:-1], plummer)["regions"]["targets"]
    assert partial["angular_resolution"] is None


def test_angular_floor_keeps_power_above_the_maximum_supported_order():
    from pynbodyext.analysis.potential_quality import potential_quality

    q = ring(size=385, offset=0.43)
    azimuth = np.arctan2(q[:, 1], q[:, 0])
    # Orthogonal lines straddling the highest supported order. The last
    # one falls outside the table even though these angles resolve it.
    tangent = 3 * np.cos(128 * azimuth) + 4 * np.sin(173 * azimuth)
    force = tangent[:, None] * np.column_stack((-q[:, 1], q[:, 0], np.zeros(len(q))))
    report = potential_quality(monopole(), q, (np.zeros(len(q)), force))
    band = report["regions"]["targets"]["angular_resolution"]
    assert len(band["minimum_rms_by_m"]) == 129
    assert band["minimum_rms_by_m"][127] == pytest.approx(5 / np.sqrt(2))
    assert band["minimum_rms_by_m"][128] == pytest.approx(4 / np.sqrt(2))
    assert band["minimum_rms"] == pytest.approx(band["residual_rms"])
    assert band["in_band_rms"] == 0
