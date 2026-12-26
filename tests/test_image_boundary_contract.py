"""The image layer's boundary.

``imaging`` and ``plot`` take plain arrays or measured values. Their annotations *name* the
binning types (``BinNDResult``, ``BinsArray``, ``BinAxis``), which is fine — a
type-checking-only import costs nothing at run time, and the binning layer registers
those names with :func:`pynbodyext.util._type.register_annotation_names` so that
``resolve_type_hints`` can resolve them.

The bridge in data.py is for annotations only. Like the other image modules
it must never import the calculator at runtime.
"""

from __future__ import annotations


def test_the_binning_types_are_registered_for_hint_resolution() -> None:
    """``resolve_type_hints`` gets the binning names without importing them."""
    from pynbodyext.calculate.bins.arrays import BinsArray
    from pynbodyext.calculate.bins.axes import BinAxis
    from pynbodyext.calculate.bins.result import BinNDResult
    from pynbodyext.plot.image._types import annotation_namespace

    namespace = annotation_namespace()
    assert namespace["BinsArray"] is BinsArray
    assert namespace["BinAxis"] is BinAxis
    assert namespace["BinNDResult"] is BinNDResult
