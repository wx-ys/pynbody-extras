"""Public API for the binning framework.

Exports the calculator nodes (:class:`Bin1D`, :class:`BinND`), the binned
result (:class:`BinNDResult`, :class:`SubBinNDResult`), the per-bin array
(:class:`BinsArray`), axis utilities (:class:`BinAxis`, :class:`BinAxisAccessor`),
registries (``register_bin_algorithm``, ``register_pipeline_transform``), and
helpers (``has_axis``, ``has_axes``).
"""

from typing import TYPE_CHECKING, Any

from pynbodyext._assembly import resolve_post as _resolve_post
from pynbodyext._routes import BINS as _BINS
from pynbodyext.calculate.interfaces import _register_builtin_factory
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

_register_builtin_factory(
    "column_coverage", lambda *args, **kwargs: _resolve_post("field.covering_fraction")(*args, **kwargs)
)

if TYPE_CHECKING:
    from pynbodyext.extensions.field_posts.coverage import ColumnCoverage as ColumnCoverage
    from pynbodyext.extensions.image_posts.morphology import M20, Clumps, Gini, ImageClumps
    from pynbodyext.extensions.image_posts.transforms import PSF
    from pynbodyext.extensions.profile_posts.bars import PeakBar
    from pynbodyext.extensions.profile_posts.fit import Fit

    from . import science as science
    from .accessors import BinParticlesAccessor
    from .archive import SavedBins
    from .arrays import BinsArray, Field1D, Field2D, Field3D
    from .axes import BIN_ALGORITHMS, BinAxis, BinAxisAccessor, has_axes, has_axis, register_bin_algorithm
    from .extensions import BinQuery, derived
    from .images import ImagePost, ImageTransform
    from .nodes import Bin1D, Bin2D, Bin3D, BinND
    from .plot import BinPlotMixin
    from .prepared import PreparedSPH, prepare_sph
    from .profiles import FitResult, PeakBarResult, ProfileData, ProfilePost
    from .result import Bin1DResult, Bin2DResult, Bin3DResult, BinNDResult, BinsResultEngine, SubBinNDResult
    from .sph_render import SphRender
    from .statistics import register_pipeline_transform, statistic


def __getattr__(name: str) -> Any:
    """Resolve a public name without importing unrelated implementations."""
    return _lazy_export(globals(), _BINS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _BINS.keys())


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
