"""Search budgets, independent sources, numerical references and nested sample reuse."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.analysis.potential import direct_field, fit_cylindrical_potential
from pynbodyext.kernels.force_reference import particle_reference
from pynbodyext.kernels.orbit_units import GRAVITY


def sphere(n=4096, basis="plummer", seed=12):
    rng = np.random.default_rng(seed)
    u = (np.arange(n) + 0.5) / n
    r = (u ** (-2 / 3) - 1) ** -0.5 if basis == "plummer" else np.sqrt(u) / (1 - np.sqrt(u))
    d = rng.normal(size=(n, 3))
    return d * (r / np.linalg.norm(d, axis=1))[:, None], np.full(n, 1e10 / n)


def truth(points):
    d = (points**2).sum(axis=1) + 1
    phi = -GRAVITY * 1e10 / np.sqrt(d)
    return phi, points * (phi / d)[:, None]


def targets(size=20, offset=0.2):
    a = 2 * np.pi * (np.arange(size) + offset) / size
    q = np.column_stack((np.cos(a), np.sin(a), np.zeros(size)))
    return {"core": 0.15 * q, "bar": q, "halo": q * 2.4 + [0, 0, 0.5]}


def scf(n=3, l=2, **opts):
    return {"basis": "plummer", "scale_radius": 1.0, "nmax": n, "lmax": l, **opts}


def grid(n=8, m=2, p=12, theta=0.0):
    return {
        "kind": "cylindrical",
        "radii": np.linspace(0, 3, n + 1),
        "heights": np.linspace(-1, 1, n + 1),
        "mmax": m,
        "nphi": p,
        "theta": theta,
    }


@pytest.mark.parametrize("kernel", ["spline", "plummer"])
def test_shell_oracle_interior_boundaries_coincident_and_distant(kernel):
    require_native()
    pos = np.array([[0.0, 0, 0], [1.0, -0.25, 0.2], [-2.0, 3.0, 4.0]])
    mass = np.array([2.0, 3.0, 5.0]) * 1e9
    eps = np.array([0.2, 0.3, 0.5])
    q = np.array([[0.0, 0, 0], [0.1, 0.0, 0], [0.2, 0, 0], [0.099, 0, 0], [30.0, 2.0, -4.0], pos[1]])
    field = direct_field(pos, mass, softening=eps, kernel=kernel, threads=1)
    v, a, d, h = particle_reference(pos, mass, eps, kernel, q, derivatives=True)
    np.testing.assert_allclose(v, field(q)[0], rtol=2e-13)
    np.testing.assert_allclose(a, field(q)[1], rtol=2e-13, atol=1e-9)
    np.testing.assert_allclose(np.trace(h, axis1=1, axis2=2), 4 * np.pi * GRAVITY * d, atol=2e-8)
    step = 1e-6
    fd = np.stack(
        [(np.asarray(field(q - j)[1]) - np.asarray(field(q + j)[1])) / (2 * step) for j in step * np.eye(3)], axis=-1
    )
    np.testing.assert_allclose(h, fd, rtol=1e-6, atol=1e-4)


def test_smooth_selection_reuses_scale_and_records_an_independent_holdout():
    from pynbodyext.analysis.adaptive import fit_adaptive_potential

    x, m = sphere()
    opts = {
        "targets": targets(),
        "validation": targets(17, 0.6),
        "goal": "smooth",
        "reference": truth,
        "candidates": [
            scf(0, 0),
            scf(4, 2),
            scf(3, 3, symmetry="axisymmetric", shrinkage=1.0),
            scf(0, 0, basis="hernquist"),
            scf(0, 0, scale_radius=2),
        ],
        "limits": {"force": 1e-4, "tangential": 1e-6},
        "frame": "aligned",
    }
    fit = fit_adaptive_potential(x, m, **opts)
    report = fit.quality
    assert report["selected"] == 0
    assert report["passed"] and report["validation"]["passed"]
    assert report["validation"]["regions"]["bar"]["count"] == 17
    assert report["search"]["projections"] == 3
    assert report["source"]["all"]["effective_count"] == pytest.approx(len(x))
    assert 0 in report["pareto"]
    assert report["reference"]["kind"] == "external" and report["goal"] == "smooth"
    assert report["source"]["all"]["softening"] is None
    assert report["source"]["all"]["statistics"]["raw"].shape == (1, 1)
    np.testing.assert_allclose(fit.components[0]["coefficients"], [[1e10]], rtol=3e-6)
    assert report["frame"] == "aligned"
    for entry in report["candidates"]:
        assert entry["fit_work"] > 0 and entry["evaluation_work"] > 0
    with pytest.raises(ValueError, match="validation"):
        fit_adaptive_potential(x, m, **(opts | {"validation": targets()}))


def test_holdout_failure_does_not_reselect_and_never_passes():
    from pynbodyext.analysis.adaptive import fit_adaptive_potential

    x, m = sphere()

    def biased(q):
        phi, acc = truth(q)
        acc[q[:, 2] > 1] *= 2
        return phi, acc

    fit = fit_adaptive_potential(
        x,
        m,
        targets=targets(),
        validation=[[1.0, 0.0, 2.0]],
        goal="smooth",
        reference=biased,
        candidates=[scf(0, 0), scf(4, 2)],
        limits={"force": 0.01},
    )
    assert fit.quality["selected"] == 0
    assert fit.quality["selection"]["passed"]
    assert not fit.quality["validation"]["passed"]
    assert not fit.quality["passed"]


@pytest.mark.parametrize("theta", [0.0, 0.35])
def test_cylindrical_nested_sample_reuse_and_tree_audit(monkeypatch, theta):
    require_native()
    from pynbodyext.analysis import potential
    from pynbodyext.analysis.adaptive import fit_adaptive_potential

    x, m = sphere(800)
    old = potential._particle_solver
    made = []

    def track(*args, **kwargs):
        made.append(old(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(potential, "_particle_solver", track)
    choices = [grid(4, 0, 6, theta), grid(8, 2, 12, theta), grid(8, 3, 12, theta)]
    fit = fit_adaptive_potential(
        x,
        m,
        targets=targets(),
        softening=0.27,
        reference_theta=theta,
        threads=1,
        candidates=choices,
        limits={"force": 0.001},
    )
    assert len(made) == 1
    report = fit.quality
    assert report["search"]["gravity_samples"] == 9 * 9 * 12
    assert report["reference"]["kind"] == ("tree" if theta else "direct")
    assert report["reference"]["check_count"] >= 3
    assert report["reference"]["force"]["p95"] < (0.1 if theta else 1e-11)
    assert report["asymptotic_mass"] is None
    assert not report["passed"]
    for conf, entry in zip(choices, report["candidates"], strict=True):
        cfg = conf.copy()
        cfg.pop("kind")
        field = fit_cylindrical_potential(x, m, softening=0.27, threads=1, **cfg)
        from pynbodyext.analysis.potential_quality import potential_quality

        ref = direct_field(x, m, softening=0.27, threads=1)
        if theta == 0:
            actual = potential_quality(field, targets(), ref, limits={"force": 0.001})
            assert entry["regions"]["bar"]["force"] == pytest.approx(actual["regions"]["bar"]["force"]["p95"])
        if entry["index"] == report["selected"]:
            np.testing.assert_allclose(field.components[0]["coefficients"], fit.components[0]["coefficients"])
    with pytest.raises(ValueError, match="outside|domain"):
        fit.acceleration([3.01, 0, 0])


def test_sources_cannot_overlap_and_exclusions_and_weights_are_accounted():
    require_native()
    from pynbodyext.analysis.adaptive import fit_adaptive_potential

    x, m = sphere(300)
    dm = np.arange(len(x)) >= 60
    disk = np.arange(len(x)) < 50
    groups = {
        "disk": {"selection": disk, "weight": 0.8, "softening": 0.3, "candidates": [grid()]},
        "halo": {"selection": dm, "softening": 0.5, "kernel": "spline", "candidates": [scf(), scf(2, 0)]},
    }
    fit = fit_adaptive_potential(x, m, components=groups, targets=targets(), threads=1)
    assert len(fit.components) == 2
    assert fit.quality["excluded_mass"] == pytest.approx(m[50:60].sum())
    assert fit.quality["source_mass"] == pytest.approx(0.8 * m[disk].sum() + m[dm].sum())
    assert fit.quality["source"]["halo"]["kernel"] == "spline"
    groups["disk"]["selection"] = np.ones(len(x), bool)
    with pytest.raises(ValueError, match="overlap"):
        fit_adaptive_potential(x, m, components=groups, targets=targets())


def test_explicit_limits_domains_units_and_unmet_budget():
    from pynbodyext.analysis.adaptive import fit_adaptive_potential

    x, m = sphere(200)
    opts = {
        "targets": targets(),
        "goal": "smooth",
        "reference": truth,
        "candidates": [scf(), scf(0, 0)],
        "limits": {"force": 1e-10},
    }
    fit = fit_adaptive_potential(SimArray(x * 1000, "pc"), m, **opts, max_terms=1)
    assert not fit.quality["passed"]
    assert fit.components[0]["coefficients"].size == 1
    for kwargs, msg in [
        ({"goal": "particles", "reference": None}, "softening"),
        ({"reference": None}, "reference"),
        ({"candidates": [grid()], "softening": 0.3, "targets": [[0, 0, 4]]}, "domain"),
        ({"candidates": [scf(basis="unknown")]}, "basis"),
        ({"candidates": [scf(unknown=1)]}, "unknown"),
        ({"max_candidates": True}, "max_candidates"),
        ({"bootstrap": 1}, "bootstrap"),
        ({"protect": [(0, 1, 2)]}, "protect"),
        ({"candidates": [scf(shrinkage=-1)]}, "shrinkage"),
    ]:
        with pytest.raises(ValueError, match=msg):
            fit_adaptive_potential(x, m, **(opts | kwargs))
