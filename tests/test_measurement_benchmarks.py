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
