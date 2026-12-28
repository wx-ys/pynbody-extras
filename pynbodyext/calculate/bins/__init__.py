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
    from pynbodyext.extensions.image_posts.morphology import (
        M20 as M20,
        Clumps as Clumps,
        Gini as Gini,
        ImageClumps as ImageClumps,
    )
    from pynbodyext.extensions.image_posts.transforms import PSF as PSF
    from pynbodyext.extensions.profile_posts.bars import PeakBar as PeakBar
    from pynbodyext.extensions.profile_posts.fit import Fit as Fit

    from . import science as science
    from .accessors import BinParticlesAccessor as BinParticlesAccessor
    from .archive import SavedBins as SavedBins
    from .arrays import BinsArray as BinsArray, Field1D as Field1D, Field2D as Field2D, Field3D as Field3D
    from .axes import (
        BIN_ALGORITHMS as BIN_ALGORITHMS,
        BinAxis as BinAxis,
        BinAxisAccessor as BinAxisAccessor,
        has_axes as has_axes,
        has_axis as has_axis,
        register_bin_algorithm as register_bin_algorithm,
    )
    from .columns import per_bin as per_bin
    from .extensions import BinQuery as BinQuery, derived as derived
    from .images import ImagePost as ImagePost, ImageTransform as ImageTransform
    from .nodes import Bin1D as Bin1D, Bin2D as Bin2D, Bin3D as Bin3D, BinND as BinND
    from .plot import BinPlotMixin as BinPlotMixin
    from .prepared import PreparedSPH as PreparedSPH, prepare_sph as prepare_sph
    from .profiles import (
        FitResult as FitResult,
        PeakBarResult as PeakBarResult,
        ProfileData as ProfileData,
        ProfilePost as ProfilePost,
    )
    from .result import (
        Bin1DResult as Bin1DResult,
        Bin2DResult as Bin2DResult,
        Bin3DResult as Bin3DResult,
        BinNDResult as BinNDResult,
        BinsResultEngine as BinsResultEngine,
        SubBinNDResult as SubBinNDResult,
    )
    from .sph_render import SphRender as SphRender
    from .statistics import register_pipeline_transform as register_pipeline_transform, statistic as statistic


def __getattr__(name: str) -> Any:
    """Resolve a public name without importing unrelated implementations."""
    return _lazy_export(globals(), _BINS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _BINS.keys())


# The trusted lazy routes come from the type imports above.
__all__ = [key for key in _BINS if key not in {"science", "ColumnCoverage"}]
