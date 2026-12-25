"""Attach scientific documentation to generated bin callbacks at their declaration.

A group shares a worked selection. Each output owns its summary and definition.
The declaration only formats text. It never calls a query factory or reads particles.
A standalone derived function can simply supply its own NumPy docstring.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_F = TypeVar("_F", bound="Callable[..., Any]")


def factory_output(func: Callable[..., Any]) -> tuple[str, str] | None:
    """Return the factory name and one example selector for this registered callback."""
    return getattr(func, "__bin_factory_output__", None)


@dataclass(frozen=True)
class Column:
    """Explain a result member, optionally selecting a particular mapping or phase entry."""

    summary: str
    notes: str
    selector: str | None = None


def column_metadata(summary: str, notes: str, *, selector: str | None = None) -> dict[str, Column]:
    """Preserve normal required dataclass fields while documenting their derived outputs."""
    return {"column": Column(summary, notes, selector)}


@dataclass(frozen=True, kw_only=True)
class ColumnGroup:
    """Share a selection, frame and conventions across columns of one bin measurement."""

    axis: str
    inputs: str
    notes: str
    sample: str = "sim"
    factory: Callable[..., Any] | None = None
    arguments: str = "()"
    result: type[Any] | None = None

    def document(self, member: str, column: Column | None = None, **labels: str) -> Callable[[_F], _F]:
        """Decorate the actual callback without wrapping it or changing its identity."""
        if column is None and self.result is not None:
            column = next((f.metadata.get("column") for f in fields(self.result) if f.name == member), None)

        def decorate(func: _F) -> _F:
            # The documentation audit reports missing entries. Calculation and replay
            # must remain available even for providers without an authored example.
            if self.result is not None:
                vars(func)["__bin_documented_by__"] = self.result
            if column is None:
                return func
            if self.factory is None:
                expression = repr(member)
            else:
                factory_name = self.factory.__name__
                selector = f"{factory_name}{self.arguments}.{column.selector or member}"
                vars(func)["__bin_factory_output__"] = factory_name, selector
                expression = "grid.queries." + selector
            geometry = (
                'Bin1D("x", edges=[-3, 0, 3]) @ Bin1D("y", edges=[-3, 0, 3])'
                if self.axis == "xy"
                else f'Bin1D("{self.axis}", edges=[0, 1, 2, 3], include_rightmost=False)'
            )
            frame = "centred, face-on" if self.axis == "rxy" else "centred"
            summary = column.summary
            for key, text in labels.items():
                summary = summary.replace("{" + key + "}", text)
            related = (
                f"See Also\n--------\nqueries.{self.factory.__name__} : Select this column and inspect its settings.\n\n"
                if self.factory
                else ""
            )
            func.__doc__ = f"""{summary}

Returns
-------
BinsArray
    One value per cell in grid axis order.

{related}Notes
-----
{column.notes} {self.notes}

Examples
--------
Use a {frame} snapshot sim with physical kpc positions and {self.inputs}.

>>> from pynbodyext.calculate import Bin1D
>>> plan = {geometry}
>>> grid = plan({self.sample})
>>> key = {expression}
>>> value = grid[key]
>>> assert value.shape == grid.shape_bins
"""
            return func

        return decorate
