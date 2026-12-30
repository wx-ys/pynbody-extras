"""Keep gravity timing and accuracy comparisons tied to identical physical samples."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "benchmarks" / "compare"


@pytest.fixture
def reports(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    return runpy.run_path(str(HERE / "gravity_solvers.py")), runpy.run_path(str(HERE / "gravity_frontier.py"))


@pytest.mark.parametrize("distribution", ["uniform", "clustered", "lattice", "zoom"])
def test_storage_experiments_preserve_masses_lengths_and_target_rows(reports, distribution):
    solver, _ = reports
    spec = {
        "seed": 12,
        "n": 125,
        "queries": 90,
        "distribution": distribution,
        "mixed": True,
        "kernel": "Spline",
        "softening": 0.1,
    }
    x, m, h, _, rows = solver["sample"](spec)
    for layout in ("columns", "morton"):
        xx, mm, hh, mapped = solver["arrange"](layout, x, m, h, rows)
        for before, after in ((x, xx), (m, mm), (h, hh)):
            np.testing.assert_array_equal(before[rows], after[mapped])
        assert xx.flags.f_contiguous if layout == "columns" else xx.flags.c_contiguous


def test_receiver_capacity_sweep_only_duplicates_dual_tree_cases(reports):
    solver, _ = reports
    args = solver["_arguments"]().parse_args(["--capacity", "7", "--target-capacity", "1", "3"])
    for method in ("fmm", "fmm_ewald", "fmmpm"):
        settings = list(solver["configurations"](args, method))
        assert [s["target_leaf_capacity"] for s in settings] == [1, 3]
        assert all(s["leaf_capacity"] == 7 for s in settings)
    for method in ("tree", "direct", "treepm", "p3m", "pm", "ewald", "tree_ewald"):
        (only,) = solver["configurations"](args, method)
        assert "target_leaf_capacity" not in only


def test_uncertain_relative_errors_do_not_define_a_lattice_front(reports):
    solver, _ = reports
    stats = solver["error"]({"acceleration": [[1e-13, 0, 0]]}, {"acceleration": [[1e-19, 0, 0]]})["acceleration"]
    assert stats["near_zero"] == 1
    assert stats["relative"] is None and stats["relative_l2"] is None
    assert stats["near_zero_absolute"]["p99"] == pytest.approx(1.0e-13 - 1.0e-19, abs=1e-20)


def test_pareto_report_separates_force_models_and_charges_preparation_once(reports):
    _, report = reports
    case = {
        "n": 1000,
        "distribution": "uniform",
        "seed": 11,
        "queries": 128,
        "tidal": False,
        "kernel": "No",
        "softening": 0,
        "mixed": False,
        "boundary": "periodic",
        "force_model": "particle",
        "python": "3",
        "platform": "win32",
        "numpy": "np",
        "scipy": "sp",
        "reference": {"method": "ewald", "threads": 1},
        "options": {"method": "p3m", "threads": 1},
        "copy_s": 0.25,
        "layout_s": 0.5,
        "build_s": 1.25,
        "first_s": 1.0,
        "warm_s": 0.125,
        "query_peak_mib": 64,
        "query_error": {"acceleration": {"relative": {"p99": 0.2}}},
    }
    points = [
        case,
        {**case, "force_model": "mesh", "options": {"method": "pm", "threads": 1}},
        {**case, "options": {"method": "p3m", "threads": 2}},
        {**case, "boundary": "isolated"},
        {**case, "mixed": True},
        {**case, "seed": 2},
        {**case, "tidal": True},
        {**case, "n": 2000},
    ]

    def grouped(phase):
        return report["observations"](points, phase, "acceleration", "relative", "p99")

    cold = grouped("cold")
    assert len(cold) == len(points)
    assert all(group[0]["seconds"] == 3.0 for group in cold.values())
    assert not grouped("self")
    assert all(group[0]["seconds"] == 0.125 for group in grouped("warm").values())
    data = [
        {"seconds": s, "error": e, "options": "config"}
        for s, e in ((3, 0.2), (2, 0.2), (1, 0.4), (1, 0.3), (3, 0.15), (4, 0.22))
    ]
    assert [(r["seconds"], r["error"]) for r in report["frontier"](data)] == [(1, 0.3), (2, 0.2), (3, 0.15)]


@pytest.mark.parametrize("script", ["gravity_solvers.py", "gravity_frontier.py", "gravity_studies.py"])
def test_benchmark_help_does_not_need_a_built_extension(script):
    text = subprocess.check_output([sys.executable, "-S", "-X", "utf8", str(HERE / script), "--help"], encoding="utf-8")
    assert "--output" in text


def test_asv_discovery_before_the_prepared_interface(monkeypatch):
    legacy = SimpleNamespace(Gravity=object, KernelKind=object)
    monkeypatch.setitem(sys.modules, "pynbodyext.gravity", legacy)
    monkeypatch.setitem(sys.modules, "pynbodyext.kernels.gravity_options", None)
    cls = runpy.run_path(str(HERE.parent / "bench_gravity_solvers.py"))["TimePreparedGravity"]
    with pytest.raises(NotImplementedError, match="predates"):
        cls().setup("ewald", 16)


@pytest.mark.parametrize("levels", [[0.0, 0.0001, 0.01], [0.0], [0.00093, 0.00099]])
def test_error_plot_axes_do_not_imply_negative_or_degenerate_errors(reports, levels):
    Figure = pytest.importorskip("matplotlib.figure").Figure
    _, report = reports
    points = [{"seconds": i + 1, "error": e} for i, e in enumerate(levels)]
    fig = Figure()
    ax = fig.subplots()
    report["_axes"](ax, points, points, None)
    low, high = ax.get_ylim()
    assert 0.0 <= low <= min(levels) <= max(levels) < high
    if min(levels):
        assert high - low < 0.5 * max(levels)


def test_octant_permutations_and_force_from_potential():
    experiment = runpy.run_path(str(HERE / "_gravity_tables.py"))

    # Symmetric quartic term and an isotropic quadratic have known parity
    # and are exact with degree five, including the one-sided stencils.
    def fields(points, **kwargs):
        return SimpleNamespace(
            potential=np.sum(points**2 + points**4, axis=1), acceleration=-(2 * points + 4 * points**3)
        )

    zero = SimpleNamespace(evaluate=lambda x, **kwargs: fields(0 * x))
    data, count = experiment["table"](zero, SimpleNamespace(evaluate=fields), 8)
    assert count == 165
    rng = np.random.default_rng(101)
    x = np.vstack([rng.uniform(-0.5, 0.5, (80, 3)), [0.5, 0, -0.5], [0, 0, 0]])
    v, a = experiment["gather"](x, data, 5)
    exact = fields(x)
    np.testing.assert_allclose(v[:, 0], exact.potential, atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(v[:, 1:], exact.acceleration, atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(a, exact.acceleration, atol=1e-13, rtol=1e-13)


def test_isolated_cell_experiment_uses_the_same_force_degree_in_both_bases():
    pytest.importorskip("scipy", minversion="1.15")
    study = runpy.run_path(str(HERE / "_gravity_basis.py"))
    x = np.array([[0.3, -0.4, 0.1], [0.1, 0.2, -0.3]])
    y = np.array([[0.5, 3.0, 0.7], [-3.0, 0.1, 0.5]])
    m = np.array([1.0, 2.0])
    for p in (3, 5, 8):
        v, a = study["cart_sink"](y, study["cart_moments"](p, x, m))
        w, b = study["harmonic_sink"](p, y, study["harmonic_moments"](p, x, m))
        np.testing.assert_allclose(v, w, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-14)
    # Force truncation through degree p-1 has a small nonzero remainder.
    delta = x[None] - y[:, None]
    direct = ((m[None, :, None] * delta) / np.linalg.norm(delta, axis=-1, keepdims=True) ** 3).sum(axis=1)
    assert 1e-12 < np.max(abs(a - direct)) < 1e-5


def test_published_sweeps_run_on_matching_frontier_samples(reports):
    solver, _ = reports
    jobs = json.loads((HERE / "gravity_sweeps.json").read_text(encoding="utf-8"))
    parser = solver["_arguments"]()
    settings = {name: parser.parse_args(command.split()) for name, command in jobs.items()}
    for opts in settings.values():
        assert opts.output is None and not opts.worker
        for method in opts.methods:
            assert list(solver["configurations"](opts, method))

    baseline = settings["t-front"]
    for name in ("t-front", "t-interlace", "t-span", "t-local", "t-bounded"):
        opts = settings[name]
        assert "pm" not in opts.methods
        for key in (
            "sizes",
            "distribution",
            "queries",
            "threads",
            "seed",
            "kernel",
            "softening",
            "mixed",
            "tidal",
            "reference_summation",
            "repeats",
        ):
            assert getattr(opts, key) == getattr(baseline, key), (name, key)
    [scale] = settings["t-span"].scales
    assert scale == pytest.approx(1.25 / min(baseline.mesh))


def test_independent_samples_keep_the_measured_parameters_and_change_the_seed(reports):
    solver, _ = reports
    study = runpy.run_path(str(HERE / "gravity_studies.py"))
    jobs = json.loads((HERE / "gravity_sweeps.json").read_text(encoding="utf-8"))
    args = solver["_arguments"]()
    measured = []
    seeds = set(study["_VALIDATION_SEEDS"])
    assert len(seeds) == 16
    for key in ("t-front", "t-interlace", "t-span"):
        trial = args.parse_args(jobs[key].split())
        assert trial.seed not in seeds
        for method in trial.methods:
            measured.extend(solver["configurations"](trial, method))
        for seed in seeds:
            sample = study["uniform"](seed)
            assert sample["n"] == trial.sizes[0] and sample["distribution"] == trial.distribution[0]
            for field in ("kernel", "mixed", "queries", "softening"):
                assert sample[field] == getattr(trial, field)
    chosen = list(study["validation_cases"]())
    assert len({json.dumps(cfg, sort_keys=True) for cfg in chosen}) == len(chosen) == 9
    assert all(cfg in measured for cfg in chosen)
