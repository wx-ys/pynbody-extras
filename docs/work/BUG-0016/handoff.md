## 2026-12-12 — Windows x64 local review

- Reproduced the optional build returning 0 despite MSVC D8021 and no output binary. Three MSVC parameter tests initially failed. A second probe confirmed WinError 206 on a long temp directory and C4819 on system code page 936.
- `python -m pytest -q tests/test_native_build_flags.py tests/test_installation_contract.py -m "not slow"` passed all 16 selected tests. Ruff passed for setup.py and the new tests.
- Using CPython 3.11.15, MSVC 14.44, pybind11 3.1.0 and cached setuptools 84.2.1, built with `python setup.py build_ext --force --build-temp <stage>/obj --build-lib <stage>/lib`. The OpenMP binary imports and `dumpbin /dependents` confirms VCOMP140.DLL. Using `PYNBODYEXT_OPENMP=0` also built a binary without this dependency.
- Used clean staged source, cached build dependencies and `uv build --offline --wheel --no-build-isolation`. Installed the wheel with `uv pip install --offline --no-deps --target <stage>/installed <wheel>` into a separate directory, then verified the imported extension path. The project environment already supplied runtime dependencies.
- For each variant `python -m pytest -q tests/test_gravity.py tests/test_bins_vcirc.py tests/test_bins_sph_render.py -m "not data and not slow"` with the staged native extension produced 52 passes and three deselections. CPython 3.13.18 also passed those tests in a serial build.
- No C++ edits, project environment replacement or release. Run the native import checks in the Ubuntu and macOS jobs before claiming results for those platforms.

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. Serial and OpenMP builds each passed 52 Windows tests. The installed native extension also imported on Ubuntu and macOS.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
