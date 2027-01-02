"""Standalone measurement comparisons share a small, dependency-free command line."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["particle_kernels", "projections", "deposition_and_groups"])
def test_comparison_help_does_not_require_a_built_checkout(name):
    script = ROOT / "benchmarks" / "compare" / f"{name}.py"
    help_text = subprocess.check_output([sys.executable, "-S", str(script), "--help"], text=True)
    for flag in ("--source", "--snapshot", "--repeats", "--save", "--compare"):
        assert flag in help_text


def test_grid_measurements_report_calls_and_membership():
    script = ROOT / "benchmarks" / "compare" / "grid_measurements.py"
    help_text = subprocess.check_output([sys.executable, "-S", str(script), "--help"], text=True)
    assert all(flag in help_text for flag in ("--source", "--particles", "--repeats"))
    report = subprocess.check_output(
        [sys.executable, str(script), "--particles", "128", "--repeats", "1"], cwd=ROOT, text=True
    )
    assert "mismatched shells 0" in report and "mismatched rings 0" in report
    assert report.count("assign=1 spin=1") == 3
    assert "assign=2 spin=2" in report
    assert "partition=1 extra_gas_reads=0" in report


def test_saved_measurements_remain_comparable(tmp_path, monkeypatch):
    from benchmarks.compare._comparison import run_comparison

    path = tmp_path / "results.npz"
    values = {"ppv_cube": np.ones(1), "profile": np.ones(1), "profile_unit": "kpc"}

    def measure(snapshot, repeats):
        assert snapshot == Path("testdata/gadget1.snap")
        return {"ms_profile": np.ones(repeats)}, values

    def invoke(flag):
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["compare", flag, str(path)])
            patch.setattr("benchmarks.compare._comparison.load_source", lambda source, kernels: None)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
                patch.setenv(key, "2")
            run_comparison("check", measure, (), exact_prefixes=("ppv_",))

    invoke("--save")
    values["profile"][0] += 1e-14
    invoke("--compare")
    values["ppv_cube"][0] += 1e-14
    with pytest.raises(AssertionError, match="ppv_cube"):
        invoke("--compare")
    values["ppv_cube"][0] = 1.0
    values["profile_unit"] = "pc"
    with pytest.raises(AssertionError, match="profile_unit"):
        invoke("--compare")


@pytest.mark.parametrize("new", [{"mass": np.ones(2)}, {"mass": 1.0, "mass_unit": "kpc"}])
def test_comparison_rejects_missing_units_or_collapsed_dimensions(tmp_path, monkeypatch, new):
    from benchmarks.compare import _comparison

    path = tmp_path / "base.npz"
    np.savez(path, mass=np.ones(2), mass_unit="kpc")
    monkeypatch.setattr(sys, "argv", ["compare", "--compare", str(path)])
    monkeypatch.setattr(_comparison, "load_source", lambda *_: None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(key, "2")
    with pytest.raises(AssertionError, match="mass"):
        _comparison.run_comparison("check", lambda *_: ({}, new), ())


def test_aggregate_slab_builds_include_fused_path(monkeypatch, capsys):
    from pynbodyext.calculate.bins import sph_render
    from pynbodyext.calculate.bins._sph import scatter

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks" / "compare"))
    from benchmarks.compare.sph_fields import measure_fields

    monkeypatch.setattr(scatter, "native_sum_builder", lambda: lambda: None)
    monkeypatch.setattr(sph_render, "pairs_for_slab", lambda: None)

    def separate():
        scatter.native_sum_builder()()
        sph_render.pairs_for_slab()
        return {}

    def batch():
        sph_render.pairs_for_slab()
        return {}

    measure_fields(separate, batch, 1)
    assert "slab builds 2 -> 1" in capsys.readouterr().out


def test_asv_commands_keep_options_and_target_the_code_owner():
    import shlex

    parser, _ = pytest.importorskip("asv.commands").make_argparser()
    commands = (ROOT / "Makefile").read_text().splitlines()
    for command in commands:
        if "$(ASV_ARGS)" not in command:
            continue
        args = command.partition("-m asv ")[2].replace("$(BENCH_FLAG)", "--bench xyz").replace("$(ASV_ARGS)", "--quick")
        args = args.replace("$(FACTOR)", "1.10").replace("$(BASE)", "main").replace("$(HEAD)", "HEAD")
        assert parser.parse_args(shlex.split(args)).quick


def test_asv_uninstalls_the_code_owner():
    import json
    import re

    conf = json.loads(re.sub(r"(?m)^\s*//.*$", "", (ROOT / "asv.conf.json").read_text()))
    assert conf["project"] == "pynbodyext"
    assert "pynbodyext" in conf["uninstall_command"][0].format(project=conf["project"]).split()


def test_orbital_action_comparison_keeps_sampling_and_force_fit_failures_visible():
    script = ROOT / "benchmarks" / "compare" / "actions.py"
    help_text = subprocess.check_output([sys.executable, "-S", str(script), "--help"], text=True)
    assert all(
        flag in help_text for flag in ("--measurements", "--source", "--per-group", "--scan", "--confocal", "--control")
    )
    report = subprocess.check_output(
        [
            sys.executable,
            str(script),
            "--particles",
            "36",
            "--repeats",
            "1",
            "--steps",
            "128",
            "--stride",
            "2",
            "--per-group",
            "1",
            "--confocal",
            "--scan",
            "--curves",
        ],
        cwd=ROOT,
        text=True,
    )
    assert "max normalized action" in report
    assert "incomplete_coverage" in report
    assert report.count("RMS log errors in radial and vertical force") == 2
    assert "confocal force fit" in report
    assert "Confocal control, points" in report
    assert "Max confocal differences" in report
    assert report.count("Held-out frequency scatter") == 3
    assert report.count("Ring grid, Rg count") == 3
    assert report.count("Epicyclic squared relative residual") == 3
    assert report.count("Energy residual over circular speed squared") == 3


def test_frozen_control_uses_elapsed_time_and_common_inertial_axes(monkeypatch, capsys):
    import runpy
    from types import SimpleNamespace

    from pynbody.array import SimArray
    from stellar_helpers import tracers

    from pynbodyext import properties as p

    folder = ROOT / "benchmarks" / "compare"
    monkeypatch.syspath_prepend(str(folder))
    control = runpy.run_path(str(folder / "actions.py"))["frozen_control"]
    model = p.isochrone_potential(1e11, 1.4)
    stars = tracers([0.8, -0.6, 0.5], [3, 6, 4], polar=0.18)
    late = p.StellarKinematics(model, axis=[0, 0, 1])(stars)
    orientation = np.eye(3)[[1, 2, 0]]
    for key, unit in (("pos", "kpc"), ("vel", "km s^-1")):
        stars[key] = SimArray(np.asarray(stars[key]) @ orientation, unit)
    early = p.StellarKinematics(model, axis=orientation[2])(stars)
    frames = {3: early, 8: late}
    h = p.radial_migration(
        frames,
        times_gyr={3: 4.0, 8: 4.03125},
        edges=[0, 5, 15],
        orientations={3: orientation, 8: np.eye(3)},
        reference=8,
    )
    control(h, frames, SimpleNamespace(steps=64, control=8, rtol=1e-11, atol=1e-13))
    out = capsys.readouterr().out
    assert "3 3 31.25" in out
    values = {
        line.split()[4]: [float(v) for v in line.split()[-2:]]
        for line in out.splitlines()
        if line.startswith("Observed and frozen RMS ")
    }
    assert len(values) == 5
    assert values["radius"][1] > 0.25
    for name, (observed, frozen) in values.items():
        assert observed < 1e-9
        if name != "radius":
            assert frozen < 1e-6
