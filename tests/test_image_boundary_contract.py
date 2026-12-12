"""The image layer's boundary.

``plot/image/`` takes plain 2-D arrays, and ``ImageData`` is the only place that
knows the calculator layer.  The layer's annotations still *name* the
binning types (``BinNDResult``, ``BinsArray``, ``BinAxis``), which is fine — a
type-checking-only import costs nothing at run time, and the binning layer registers
those names with :func:`pynbodyext.util._type.register_annotation_names` so that
``resolve_type_hints`` can resolve them.

The bridge in data.py is for annotations only. Like the other image modules
it must never import the calculator at runtime.
"""

from __future__ import annotations

import pathlib

from import_graph import runtime_importers

import pynbodyext

#: Modules whose import of ``pynbodyext.core.calculate`` is the violation.
_CALCULATOR = "pynbodyext.core.calculate"


def test_the_image_layer_has_no_runtime_calculator_imports() -> None:
    package = pathlib.Path(pynbodyext.__file__).parent
    image_root = package / "plot"
    offenders: list[str] = []
    for importer, modules in runtime_importers(image_root, package_root=package.parent).items():
        for module in modules:
            if module == _CALCULATOR or module.startswith(f"{_CALCULATOR}."):
                offenders.append(f"{importer}: {module}")
    assert offenders == []


def test_the_binning_types_are_registered_for_hint_resolution() -> None:
    """``resolve_type_hints`` gets the binning names without importing them."""
    from pynbodyext.core.calculate.bins.arrays import BinsArray
    from pynbodyext.core.calculate.bins.axes import BinAxis
    from pynbodyext.core.calculate.bins.result import BinNDResult
    from pynbodyext.plot.image._types import annotation_namespace

    namespace = annotation_namespace()
    assert namespace["BinsArray"] is BinsArray
    assert namespace["BinAxis"] is BinAxis
    assert namespace["BinNDResult"] is BinNDResult


# The scanner's own self-test lives in ``test_package_layers_contract.py``, which
# uses the same helpers; one copy is enough to keep them honest.
