"""A single root project provides storage and imaging on a default installation."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from email.message import Message
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from scripts.check_installation_artifacts import _check_guide_paths, check_metadata, check_sdist

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = {"postgres", "dev", "bench", "gpu"}


def metadata(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_root_owns_the_import_package_with_storage_and_imaging():
    data = metadata(ROOT / "pyproject.toml")
    assert data["project"]["name"] == "pynbodyext"
    assert data["project"]["requires-python"] == ">=3.11"
    deps = {Requirement(d).name.lower(): Requirement(d) for d in data["project"]["dependencies"]}
    assert {"psycopg", "psycopg-binary", "pynbodyext-core"}.isdisjoint(deps)
    assert str(deps["pynbody"].specifier) == ">=2.8.0"
    assert data["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "pynbodyext.__version__"}
    assert set(data["project"]["optional-dependencies"]) == EXTRAS
    assert "wgpu" not in deps
    assert data["project"]["optional-dependencies"]["gpu"] == ["wgpu>=0.31,<0.32"]
    for dep in ("sqlalchemy>=2.0", "powerbin>=1.1", "cmyt>=2,<3"):
        assert deps[Requirement(dep).name] == Requirement(dep)
    assert data["project"]["optional-dependencies"]["postgres"] == ["psycopg[binary]>=3.1"]


def test_root_declares_the_single_generated_disclosure_resource():
    package_data = metadata(ROOT / "pyproject.toml")["tool"]["setuptools"]["package-data"]
    assert set(package_data["pynbodyext"]) == {"**/*.css", "py.typed", "_disclosure.json.gz", "util/default.mplstyle"}


def test_artifact_checker_rejects_missing_duplicate_and_raw_guide_data():
    resource = "pynbodyext/_disclosure.json.gz"
    _check_guide_paths(["README.md", "pynbodyext/py.typed", resource])
    for files in ([], [resource, resource], [resource, "pynbodyext/calculate/README.md"]):
        with pytest.raises(AssertionError, match="_disclosure"):
            _check_guide_paths(files)


def test_lock_matches_the_single_root_project():
    root = metadata(ROOT / "pyproject.toml")
    assert "workspace" not in root["tool"].get("uv", {})
    assert not (ROOT / "packages/pynbodyext/pyproject.toml").exists()
    packages = {p["name"]: p for p in metadata(ROOT / "uv.lock")["package"]}
    assert "pynbodyext-core" not in packages
    assert {"psycopg", "psycopg-binary"} <= packages.keys()
    project = packages["pynbodyext"]
    assert project["source"] == {"editable": "."}
    assert set(project["optional-dependencies"]) == EXTRAS
    assert {p["name"] for p in project["dependencies"]} == {
        Requirement(d).name.lower() for d in root["project"]["dependencies"]
    }


def test_built_metadata_rejects_missing_defaults_or_old_extras():
    from pynbodyext import __version__

    message = Message()
    message["Name"] = "pynbodyext"
    message["Version"] = __version__
    message["Requires-Python"] = ">=3.11"
    for name in EXTRAS:
        message["Provides-Extra"] = name
    for req in ("powerbin>=1.1", "cmyt>=2,<3", 'psycopg[binary]>=3.1; extra == "postgres"'):
        message["Requires-Dist"] = req
    with pytest.raises(AssertionError, match="sqlalchemy"):
        check_metadata(message, ROOT)
    message["Requires-Dist"] = "sqlalchemy>=2.0"
    assert check_metadata(message, ROOT) == __version__
    message["Provides-Extra"] = "store"
    with pytest.raises(AssertionError):
        check_metadata(message, ROOT)


def _build(source, output, kind):
    subprocess.run(
        [
            "uv",
            "build",
            "--" + kind,
            "--out-dir",
            str(output),
            "--default-index",
            "https://pypi.org/simple",
            str(source),
        ],
        check=True,
    )
    return next(output.glob("*.tar.gz" if kind == "sdist" else "*.whl"))


@pytest.fixture(scope="module")
def source_artifacts(tmp_path_factory):
    """PEP 517 builds; copy inputs to avoid touching checkout egg-info/build state."""
    stage = tmp_path_factory.mktemp("distribution")
    source = stage / "source"
    source.mkdir()
    for name in ["pyproject.toml", "setup.py", "README.md", "LICENSE", "MANIFEST.in"]:
        path = ROOT / name
        if path.exists():
            shutil.copyfile(path, source / name)
    for name in ["pynbodyext", "cpp"]:
        if (ROOT / name).exists():
            shutil.copytree(
                ROOT / name,
                source / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd", "*.egg-info", "build", "dist"),
            )
    # Keep the source and PEP 517 build environment isolated, but reuse uv's download cache.
    return source, _build(source, stage / "artifacts", "sdist")


@pytest.mark.slow
def test_actual_sdist_contains_native_headers_and_css(source_artifacts):
    source, sdist = source_artifacts
    check_sdist(sdist, source)


def test_build_backend_floor_supports_spdx_license_metadata():
    from packaging.version import Version

    data = metadata(ROOT / "pyproject.toml")
    requirement = next(Requirement(r) for r in data["build-system"]["requires"] if Requirement(r).name == "setuptools")
    assert Version("77.0.0") in requirement.specifier
    assert Version("76.0.0") not in requirement.specifier
