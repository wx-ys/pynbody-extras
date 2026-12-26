"""Pin the private pynbody renderer surface the SPH view is built on.

``pynbodyext.calculate.bins.sph_render`` renders through
``pynbody.sph._render``, which is private and positional-argument only.  These tests
exist so that an upstream change to that surface fails here, with the parameter list
in the failure message, instead of silently changing the numbers a user sees.
``_pynbody_render`` is the only module allowed to call it.

If upstream renames or reorders a parameter, update
``pynbodyext/calculate/bins/_sph/_pynbody_render.py`` and this file together.
"""

from __future__ import annotations

import ast
import inspect


def test_pynbody_floor_excludes_the_broken_3d_grid_renderer() -> None:
    """BUG-0002: both installation metadata and the environment require the fix."""
    import importlib.metadata
    import pathlib
    import tomllib

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    project = tomllib.loads((pathlib.Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    requirement = next(Requirement(dep) for dep in project["dependencies"] if Requirement(dep).name == "pynbody")
    # Pin an explicit lower bound: excluding only 2.3.3 would still allow 2.4-2.7.
    assert any(
        bound.operator == ">=" and Version(bound.version) >= Version("2.8.0")
        for bound in requirement.specifier
    )
    assert requirement.specifier.contains("2.8.0")
    assert not requirement.specifier.contains("2.3.3")
    assert Version(importlib.metadata.version("pynbody")) >= Version("2.8.0")
    python_versions = SpecifierSet(project["requires-python"])
    assert python_versions.contains("3.11")
    assert not python_versions.contains("3.10")


def test_render_image_signature_is_pinned() -> None:
    from pynbody.sph import _render

    from pynbodyext.calculate.bins._sph._pynbody_render import RENDER_IMAGE_PARAMS

    assert tuple(inspect.signature(_render.render_image).parameters) == RENDER_IMAGE_PARAMS


def test_to_3d_grid_signature_is_pinned() -> None:
    from pynbody.sph import _render

    from pynbodyext.calculate.bins._sph._pynbody_render import TO_3D_GRID_PARAMS

    assert tuple(inspect.signature(_render.to_3d_grid).parameters) == TO_3D_GRID_PARAMS


def test_only_the_adapter_calls_pynbody_private_renderers() -> None:
    """No module but the adapter may import ``pynbody.sph._render``."""
    import pathlib

    import pynbodyext

    package = pathlib.Path(pynbodyext.__file__).parent
    offenders = []
    adapter = package / "calculate" / "bins" / "_sph" / "_pynbody_render.py"
    for path in sorted(package.rglob("*.py")):
        if path == adapter:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            if "pynbody.sph._render" in names:
                offenders.append(f"{path.relative_to(package).as_posix()}:{node.lineno}")
    assert offenders == []
