"""Public API for the binning framework.

Exports the calculator nodes (:class:`Bin1D`, :class:`BinND`), the binned
result (:class:`BinNDResult`, :class:`SubBinNDResult`), the per-bin array
(:class:`BinsArray`), axis utilities (:class:`BinAxis`, :class:`BinAxisAccessor`),
registries (``register_bin_algorithm``, ``register_pipeline_transform``), and
helpers (``has_axis``, ``has_axes``).
"""

from typing import TYPE_CHECKING, Any

from pynbodyext._assembly import resolve_post as _resolve_post
from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.util._module_aliases import preserve_imports as _preserve_imports
from pynbodyext.util._type import register_annotation_names

from . import images as _images, profiles as _profiles, science as science
from ._measurements import _bars, _dynamics, _spin
from .accessors import BinParticlesAccessor
from .archive import SavedBins
from .arrays import BinsArray, Field1D, Field2D, Field3D
from .axes import BIN_ALGORITHMS, BinAxis, BinAxisAccessor, has_axes, has_axis, register_bin_algorithm

# Register built-ins once the result type and the query service are available.
from .builtins import basic as _basic  # noqa: F401
from .extensions import BinQuery, derived
from .images import ImagePost, ImageTransform
from .nodes import Bin1D, Bin2D, Bin3D, BinND
from .plot import BinPlotMixin
from .prepared import PreparedSPH, prepare_sph
from .profiles import FitResult, PeakBarResult, ProfileData, ProfilePost
from .result import Bin1DResult, Bin2DResult, Bin3DResult, BinNDResult, BinsResultEngine, SubBinNDResult
from .sph_render import SphRender
from .statistics import register_pipeline_transform, statistic

# Old pickles name the defining modules of three public measurement functions.
# Alias the existing modules so that no decorators or registrations run twice.
_preserve_imports(__name__, _bars, _dynamics, _spin)

register_node_factory(
    "column_coverage", lambda *args, **kwargs: _resolve_post("field.covering_fraction")(*args, **kwargs)
)

if TYPE_CHECKING:
    from .gas_maps import ColumnCoverage as ColumnCoverage
    from .images import M20, PSF, Clumps, Gini, ImageClumps
    from .profiles import Fit, PeakBar


def __getattr__(name: str) -> Any:
    """Preserve historical names without activating unrelated operations."""
    if name == "ColumnCoverage":
        return _resolve_post("field.covering_fraction")
    if name in {"Gini", "M20", "PSF", "Clumps", "ImageClumps"}:
        return getattr(_images, name)
    if name in {"Fit", "PeakBar"}:
        return getattr(_profiles, name)
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))


# The image layer's annotations mention these three types without importing this
# package (ADR-0004); registering the names here is what lets
# ``plot.image.resolve_type_hints`` resolve them.  Keep this in step with the
# boundary contract test in ``tests/test_image_boundary_contract.py``.
register_annotation_names(BinAxis=BinAxis, BinNDResult=BinNDResult, BinsArray=BinsArray)

__all__ = [
    "BIN_ALGORITHMS",
    "register_bin_algorithm",
    "register_pipeline_transform",
    "has_axis",
    "has_axes",
    "Bin1D",
    "Bin2D",
    "Bin3D",
    "Bin1DResult",
    "Bin2DResult",
    "Bin3DResult",
    "Field1D",
    "Field2D",
    "Field3D",
    "BinQuery",
    "derived",
    "statistic",
    "ProfileData",
    "ProfilePost",
    "ImagePost",
    "ImageTransform",
    "Gini",
    "M20",
    "PSF",
    "Clumps",
    "ImageClumps",
    "PeakBar",
    "Fit",
    "PeakBarResult",
    "FitResult",
    "BinND",
    "BinAxis",
    "BinAxisAccessor",
    "BinNDResult",
    "SavedBins",
    "SubBinNDResult",
    "BinsArray",
    "BinsResultEngine",
    "BinParticlesAccessor",
    "BinPlotMixin",
    "SphRender",
    "PreparedSPH",
    "prepare_sph",
]
