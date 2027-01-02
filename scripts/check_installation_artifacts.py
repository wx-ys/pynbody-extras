"""Check a wheel built from the sdist or probe an isolated installation.

Examples:
  python scripts/check_installation_artifacts.py inspect PACKAGE.whl PACKAGE.tar.gz --source SOURCE
  /tmp/venv/bin/python -I /absolute/path/scripts/check_installation_artifacts.py probe native
"""

from __future__ import annotations

import argparse
import ast
import csv
import email
import email.message
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from importlib import machinery
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

DISCLOSURE = "pynbodyext/_disclosure.json.gz"


def _check_guide_paths(names: Iterable[str]) -> None:
    """Ship the compressed index once and leave raw guide and audit files in the checkout."""
    assets = [n for n in names if n.startswith("pynbodyext/") and n.endswith((".md", ".json", ".csv", ".gz"))]
    assert assets == [DISCLOSURE], f"expected only {DISCLOSURE} as documentation data, found {assets}"


def check_metadata(message: email.message.Message, source: Path) -> str:
    """Validate built metadata independently of the installation environment."""
    from packaging.requirements import Requirement

    tree = ast.parse((source / "pynbodyext/__init__.py").read_text(encoding="utf-8"))
    (version,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    ]
    assert message["Name"] == "pynbodyext" and message["Version"] == version
    assert message["Requires-Python"] == ">=3.11"
    assert set(message.get_all("Provides-Extra", [])) == {"postgres", "dev", "bench", "gpu"}
    deps = [Requirement(r) for r in message.get_all("Requires-Dist", [])]
    assert all(r.url is None and r.name != "pynbodyext-core" for r in deps)
    defaults = {r.name.lower(): r for r in deps if r.marker is None}
    for spec in ("sqlalchemy>=2.0", "powerbin>=1.1", "cmyt>=2,<3"):
        req = Requirement(spec)
        assert defaults.get(req.name) == req, f"missing default dependency {req}"
    assert {"psycopg", "psycopg-binary", "wgpu"}.isdisjoint(defaults)
    postgres = [r for r in deps if r.marker and r.marker.evaluate({"extra": "postgres"})]
    assert len(postgres) == 1 and postgres[0].name == "psycopg"
    assert postgres[0].extras == {"binary"} and str(postgres[0].specifier) == ">=3.1"
    return version


def check_sdist(sdist: Path, source: Path) -> int:
    """Validate sdist files using archive paths on every host OS."""
    required = {
        path.relative_to(source).as_posix()
        for path in (source / "cpp").rglob("*")
        if path.suffix in {".cpp", ".h", ".hpp"}
    }
    with tarfile.open(sdist) as archive:
        # A source distribution has one top-level name-version directory.
        members = {name.partition("/")[2]: name for name in archive.getnames()}
        metadata = archive.extractfile(members["PKG-INFO"])
        assert metadata
        check_metadata(email.message_from_bytes(metadata.read()), source)
        assert required <= members.keys(), f"missing sdist inputs: {sorted(required - members.keys())}"
        assert {"cpp/gravity/octree.hpp", "cpp/image/scatter.hpp"} <= members.keys()
        css = "pynbodyext/calculate/display.css"
        assert {
            css,
            "pynbodyext/util/default.mplstyle",
            "pynbodyext/py.typed",
            "setup.py",
            "pyproject.toml",
            "README.md",
            "LICENSE",
        } <= members.keys()
        theme = archive.extractfile(members[css])
        assert theme and b".pynbodyext-calc-card" in theme.read()
        _check_guide_paths(name.partition("/")[2] for name in archive.getnames())
        guide = archive.extractfile(members[DISCLOSURE])
        assert guide and guide.read() == (source / DISCLOSURE).read_bytes()
        assert not any(n.endswith((".so", ".pyd")) or "/.venv/" in n or "/testdata/" in n for n in members.values())
    return len(required)


def inspect_artifacts(wheel_path: Path, sdist: Path, source: Path) -> dict:
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()
        (metadata,) = [name for name in names if name.endswith("/METADATA")]
        version = check_metadata(email.message_from_bytes(wheel.read(metadata)), source)
        record = next(n for n in names if n.endswith("/RECORD"))
        recorded = {r[0] for r in csv.reader(io.StringIO(wheel.read(record).decode()))}
        assert set(names) == recorded, "wheel RECORD does not cover its file inventory"
        imports = {n for n in names if n.startswith("pynbodyext/")}
        source_files = {p.relative_to(source).as_posix() for p in (source / "pynbodyext").rglob("*.py")}
        assert source_files <= imports, f"missing source modules: {sorted(source_files - imports)}"
        # Incremental builds can retain moved modules.
        stale = {n for n in imports - source_files if n.endswith(".py") or n.startswith("pynbodyext/core/")}
        assert not stale, f"stale wheel files: {sorted(stale)}"
        native = [n for n in imports if any(n.endswith(s) for s in machinery.EXTENSION_SUFFIXES)]
        assert native, "supported native artifact has no compiled extension"
        css = "pynbodyext/calculate/display.css"
        assert {"pynbodyext/py.typed", "pynbodyext/util/default.mplstyle"} <= set(imports)
        assert b".pynbodyext-calc-card" in wheel.read(css)
        _check_guide_paths(names)
        assert wheel.read(DISCLOSURE) == (source / DISCLOSURE).read_bytes()
    return {
        "version": version,
        "import_files": len(imports),
        "native": native,
        "sdist_native_inputs": check_sdist(sdist, source),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wheel_path, sdist)},
    }


def _check_installed_resources() -> None:
    import importlib.resources

    from pynbodyext import disclose

    package = importlib.resources.files("pynbodyext")
    assert package.joinpath("py.typed").is_file()
    assert package.joinpath("util/default.mplstyle").is_file()
    assert importlib.resources.files("pynbodyext.calculate").joinpath("display.css").is_file()
    assert package.joinpath(Path(DISCLOSURE).name).is_file()
    assert disclose("docs/agent/bars.md")["sections"]


def _check_default_features() -> None:
    """Exercise the providers without installing any extras."""
    from tempfile import TemporaryDirectory

    from powerbin import PowerBin

    from pynbodyext import Database
    from pynbodyext.plot.image import get_cmap

    assert callable(PowerBin) and get_cmap("cmyt.arbre").name == "cmyt.arbre"
    with TemporaryDirectory() as folder, Database(str(Path(folder) / "probe.sqlite")) as db:
        assert db.database_id


def probe(native_mode: str) -> dict:
    import importlib.metadata
    import importlib.util
    import warnings

    # Exercise the wheel before even importing its scientific dependencies.
    from pynbodyext import disclose

    assert "calculator/BinND" in disclose()
    assert "post/profile.bar" in disclose(kind="post", system="profile")
    assert "binnd/derived/A2" in disclose(axes=("rxy",))
    assert "A2" in disclose("binnd/query/fourier", level=2)["details"]["outputs"]
    assert not {"numpy", "pynbody", "sqlalchemy", "pynbodyext.calculate"} & set(sys.modules)

    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    import pynbodyext
    from pynbodyext.properties import ParamSum

    package = Path(pynbodyext.__file__).resolve()
    assert not package.is_relative_to(Path(__file__).resolve().parents[1]), package
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert importlib.metadata.version("pynbodyext") == pynbodyext.__version__
    _check_installed_resources()
    assert "pynbodyext.orm" not in sys.modules
    _check_default_features()
    sim = pynbody.new(dm=2)
    sim["mass"] = SimArray([6.0, 0.0], "Msol")
    sim["pos"] = SimArray(np.zeros((2, 3)), "kpc")
    sim["smooth"] = SimArray([0.0, 0.0], "kpc")
    assert ParamSum("mass").run(sim).value == 6.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import pynbodyext.gravity
    from pynbodyext.calculate import Bin1D
    from pynbodyext.util import deps

    bins = Bin1D("rxy", vmin="1 kpc", vmax="3 kpc", nbins=2)(sim)
    if native_mode == "native":
        import pynbodyext._native

        assert deps.GRAVITY_NATIVE_AVAILABLE
        for kernel in (
            "bin_percentile",
            "ellipsoid_indices",
            "grid_projection",
            "ppv_broaden_columns",
            "sph_deposit",
            "clump_groups",
            "chunk_moments",
            "lic_trace",
            "lic_fast_batch",
            "lic_disks",
            "lic_unsteady",
            "lic_fast",
            "lic_paths",
        ):
            assert callable(getattr(pynbodyext._native, kernel)), kernel
        assert len(bins["vcirc"]) == 2
    else:
        assert importlib.util.find_spec("pynbodyext._native") is None
        assert not deps.GRAVITY_NATIVE_AVAILABLE
        assert "is not built" in deps.native_unavailable_reason()
        assert any(issubclass(w.category, deps.NativeExtensionWarning) for w in caught)
        try:
            bins["vcirc"]
        except ImportError as exc:
            assert exc.name == "pynbodyext._native"
        else:
            raise AssertionError("vcirc must explain missing native")
    return {"package": str(package), "native": deps.GRAVITY_NATIVE_AVAILABLE, "mass": 6}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    artifacts = sub.add_parser("inspect")
    artifacts.add_argument("wheel", type=Path)
    artifacts.add_argument("sdist", type=Path)
    artifacts.add_argument("--source", type=Path, required=True)
    installed = sub.add_parser("probe")
    installed.add_argument("native", choices=("native", "missing"))
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_artifacts(args.wheel, args.sdist, args.source)
    else:
        result = probe(args.native)
    print(json.dumps(result, indent=2))
