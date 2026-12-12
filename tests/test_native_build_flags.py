"""Test setup.py with compiler doubles, including on a core-only development installation."""

import runpy
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def build(monkeypatch):
    # PEP 517 installs these in the build environment, outside the test environment.
    class BuildExt:
        def build_extensions(self):
            pass

    def extension(name, **kwargs):
        return SimpleNamespace(extra_compile_args=kwargs.get("extra_compile_args", []), extra_link_args=[])

    helpers = SimpleNamespace(Pybind11Extension=extension, build_ext=BuildExt)
    monkeypatch.setitem(sys.modules, "pybind11.setup_helpers", helpers)
    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(setup=lambda **kwargs: None))
    monkeypatch.delenv("PYNBODYEXT_OPENMP", raising=False)
    setup = runpy.run_path(str(Path(__file__).resolve().parents[1] / "setup.py"))
    command = setup["BuildExt"]()
    command.compiler = Mock()
    command.extensions = setup["ext_modules"]
    return command


@pytest.mark.parametrize(
    "platform,compiler,compile_flags,link_flags",
    [
        ("win32", "msvc", ["/openmp"], []),
        ("linux", "unix", ["-fopenmp"], ["-fopenmp"]),
        ("win32", "mingw32", ["-fopenmp"], ["-fopenmp"]),
        (
            "darwin",
            "unix",
            ["-Xpreprocessor", "-fopenmp", "-I/opt/omp/include"],
            ["-L/opt/omp/lib", "-lomp", "-Wl,-rpath,/opt/omp/lib"],
        ),
    ],
)
def test_probe_and_extension_use_matching_openmp_flags(
    build, monkeypatch, platform, compiler, compile_flags, link_flags
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(build.build_extensions.__globals__, "_libomp_prefixes", lambda: [PurePosixPath("/opt/omp")])
    build.compiler.compiler_type = compiler
    build.build_extensions()
    assert build.compiler.compile.call_args.kwargs["extra_postargs"] == compile_flags
    assert build.compiler.link_executable.call_args.kwargs["extra_postargs"] == link_flags
    (ext,) = build.extensions
    assert ext.extra_compile_args == (["/O2", "/utf-8"] if compiler == "msvc" else ["-O2"]) + compile_flags
    assert ext.extra_link_args == link_flags


@pytest.mark.parametrize("compiler", ["msvc", "unix"])
@pytest.mark.parametrize("disabled", [True, False])
def test_serial_build_works_after_opt_out_or_link_failure(build, monkeypatch, compiler, disabled):
    monkeypatch.setattr(sys, "platform", "win32" if compiler == "msvc" else "linux")
    build.compiler.compiler_type = compiler
    if disabled:
        monkeypatch.setenv("PYNBODYEXT_OPENMP", "0")
    else:
        build.compiler.link_executable.side_effect = OSError("missing OpenMP runtime")
    build.build_extensions()
    assert build.compiler.compile.called != disabled
    (ext,) = build.extensions
    assert ext.extra_compile_args == (["/O2", "/utf-8"] if compiler == "msvc" else ["-O2", "-Wno-unknown-pragmas"])
    assert ext.extra_link_args == []


def test_openmp_probe_does_not_repeat_an_absolute_temp_directory(build):
    # setuptools mirrors the source path under output_dir. Repeating a long
    # Windows TEMP path can exceed MAX_PATH before MSVC starts (WinError 206).
    build.compiler.compiler_type = "msvc"
    build.build_extensions()
    (source,) = build.compiler.compile.call_args.args[0]
    assert not Path(source).is_absolute()
    assert not Path(source).parent.exists()
