"""ADR-019: one code owner, exact full/core coupling, standalone source artifacts."""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from packaging.requirements import Requirement

from scripts.check_installation_artifacts import _check_guide_paths, core_sdist, full_wheel

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = {"image", "store", "postgres", "dev", "bench", "gpu"}


def metadata(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def source_version(root=ROOT):
    tree = ast.parse((root / "pynbodyext/__init__.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets))


def test_core_owns_the_existing_import_package_without_mandatory_orm():
    data = metadata(ROOT / "pyproject.toml")
    assert data["project"]["name"] == "pynbodyext-core"
    assert data["project"]["requires-python"] == ">=3.11"
    deps = {Requirement(d).name.lower(): Requirement(d) for d in data["project"]["dependencies"]}
    assert {"sqlalchemy", "psycopg", "psycopg-binary"}.isdisjoint(deps)
    assert str(deps["pynbody"].specifier) == ">=2.8.0"
    assert data["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "pynbodyext.__version__"}
    assert set(data["project"]["optional-dependencies"]) == EXTRAS
    assert "wgpu" not in deps
    assert data["project"]["optional-dependencies"]["gpu"] == ["wgpu>=0.31,<0.32"]
    assert data["project"]["optional-dependencies"]["store"] == ["sqlalchemy>=2.0"]
    assert set(data["project"]["optional-dependencies"]["postgres"]) == {"sqlalchemy>=2.0", "psycopg[binary]>=3.1"}


def test_core_declares_the_single_generated_disclosure_resource():
    package_data = metadata(ROOT / "pyproject.toml")["tool"]["setuptools"]["package-data"]
    assert set(package_data["pynbodyext"]) == {"**/*.css", "py.typed", "_disclosure.json.gz"}


def test_artifact_checker_rejects_missing_duplicate_and_raw_guide_data():
    resource = "pynbodyext/_disclosure.json.gz"
    _check_guide_paths(["README.md", "pynbodyext/py.typed", resource])
    for files in ([], [resource, resource], [resource, "pynbodyext/calculate/README.md"]):
        with pytest.raises(AssertionError, match="_disclosure"):
            _check_guide_paths(files)


def test_full_is_metadata_only_and_forwards_exact_version_extras():
    path = ROOT / "packages/pynbodyext/pyproject.toml"
    assert path.is_file(), "full member must exist"
    data = metadata(path)
    version = source_version()
    assert data["project"]["name"] == "pynbodyext"
    assert data["project"]["version"] == version
    assert data["project"]["requires-python"] == ">=3.11"
    assert set(data["project"]["dependencies"]) == {f"pynbodyext-core=={version}", "sqlalchemy>=2.0"}
    assert data["tool"]["setuptools"]["packages"] == []
    assert data["tool"]["uv"]["sources"] == {"pynbodyext-core": {"workspace": True}}
    assert data["project"]["optional-dependencies"] == {
        name: [f"pynbodyext-core[{name}]=={version}"] for name in EXTRAS}
    assert data["build-system"]["build-backend"] == "setuptools.build_meta"


def test_workspace_and_lock_cover_both_local_distributions():
    root = metadata(ROOT / "pyproject.toml")
    assert root.get("tool", {}).get("uv", {}).get("workspace", {}).get("members") == ["packages/pynbodyext"]
    packages = {p["name"]: p for p in metadata(ROOT / "uv.lock")["package"]}
    assert {"psycopg", "psycopg-binary"} <= packages.keys()
    for name, path in [("pynbodyext-core", "."), ("pynbodyext", "packages/pynbodyext")]:
        assert name in packages
        if name == "pynbodyext":
            assert packages[name]["version"] == source_version()
        else:
            # uv leaves version unset for a dynamic editable member.
            assert "version" not in packages[name]
        assert packages[name]["source"] == {"editable": path}


def test_version_synchronizer_detects_drift_and_updates_all_requirements(tmp_path):
    script = ROOT / "scripts/sync_distribution_versions.py"
    assert script.is_file(), "version synchronization tool must exist"
    (tmp_path / "pynbodyext").mkdir()
    (tmp_path / "pynbodyext/__init__.py").write_text('__version__ = "9.8.7"\nraise RuntimeError("must not import")\n')
    member = tmp_path / "packages/pynbodyext/pyproject.toml"
    member.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "packages/pynbodyext/pyproject.toml", member)
    args = [sys.executable, str(script), "--root", str(tmp_path)]
    before = member.read_bytes()
    result = subprocess.run([*args, "--check"], check=False, capture_output=True, text=True)
    assert result.returncode == 1 and "out of sync" in result.stderr
    assert member.read_bytes() == before
    subprocess.run(args, check=True)
    data = metadata(member)["project"]
    assert data["version"] == "9.8.7"
    assert data["dependencies"] == ["pynbodyext-core==9.8.7", "sqlalchemy>=2.0"]
    assert data["optional-dependencies"] == {n: [f"pynbodyext-core[{n}]==9.8.7"] for n in EXTRAS}
    after = member.read_bytes()
    subprocess.run(args, check=True)
    assert member.read_bytes() == after
    subprocess.run([*args, "--check"], check=True)


def _build(source, output, kind, env):
    subprocess.run(["uv", "build", "--" + kind, "--out-dir", str(output),
                    "--default-index", "https://pypi.org/simple", str(source)], env=env, check=True)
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
    for name in ["pynbodyext", "cpp", "packages"]:
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, source / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd", "*.egg-info", "build", "dist"))
    # Windows process startup needs SystemRoot. Keep temp paths and the
    # interpreter selected by uv, leaving build isolation to the PEP 517 frontend.
    env = os.environ.copy()
    env.setdefault("UV_CACHE_DIR", str(stage / "uv-cache"))
    return source, _build(source, stage / "artifacts", "sdist", env), env


@pytest.mark.slow
def test_actual_core_sdist_contains_native_headers_and_css(source_artifacts):
    source, sdist, _ = source_artifacts
    core_sdist(sdist, source)


@pytest.mark.slow
def test_full_sdist_rebuild_has_exact_portable_metadata_and_no_code(source_artifacts):
    source, _, env = source_artifacts
    member = source / "packages/pynbodyext"
    assert member.is_dir(), "full member must exist"
    # uv unpacks the sdist below the output directory. Avoid pytest's long
    # per-test directory names plus setuptools' nested Windows egg-info paths.
    with TemporaryDirectory() as temp:
        output = Path(temp)
        sdist = _build(member, output, "sdist", env)
        wheel = _build(sdist, output, "wheel", env)
        assert full_wheel(wheel)["version"] == source_version()


@pytest.mark.parametrize("owned_file", ["pynbodyext/__init__.py", "pynbodyext/_disclosure.json.gz"])
def test_artifact_checker_rejects_code_ownership_in_full_wheel(tmp_path, owned_file):
    script = ROOT / "scripts/check_installation_artifacts.py"
    assert script.is_file(), "artifact checker must exist"
    bad = tmp_path / "bad.whl"
    with zipfile.ZipFile(bad, "w") as wheel:
        wheel.writestr(owned_file, "")
        wheel.writestr("pynbodyext-0.0.1.dist-info/METADATA", "Name: pynbodyext\nVersion: 0.0.1\n")
    result = subprocess.run([sys.executable, str(script), "full-wheel", str(bad)], check=False, capture_output=True, text=True)
    assert result.returncode != 0
    assert "owns import files" in result.stderr


@pytest.mark.parametrize("path", ["pyproject.toml", "packages/pynbodyext/pyproject.toml"])
def test_build_backend_floor_supports_spdx_license_metadata(path):
    from packaging.version import Version
    data = metadata(ROOT / path)
    requirement = next(Requirement(r) for r in data["build-system"]["requires"] if Requirement(r).name == "setuptools")
    assert Version("77.0.0") in requirement.specifier
    assert Version("76.0.0") not in requirement.specifier
