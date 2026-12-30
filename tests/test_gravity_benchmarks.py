"""Keep gravity timing and accuracy comparisons tied to identical physical samples."""

import runpy
import subprocess
import sys
from pathlib import Path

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


@pytest.mark.parametrize("script", ["gravity_solvers.py", "gravity_frontier.py"])
def test_benchmark_help_does_not_need_a_built_extension(script):
    text = subprocess.check_output([sys.executable, "-S", "-X", "utf8", str(HERE / script), "--help"], encoding="utf-8")
    assert "--output" in text


def test_asv_discovery_before_the_prepared_interface(monkeypatch):
    from types import SimpleNamespace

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
