"""Public API for the binning framework.

Exports the calculator nodes (:class:`Bin1D`, :class:`BinND`), the binned
result (:class:`BinNDResult`, :class:`SubBinNDResult`), the per-bin array
(:class:`BinsArray`), axis utilities (:class:`BinAxis`, :class:`BinAxisAccessor`),
registries (``register_bin_algorithm``, ``register_pipeline_transform``), and
helpers (``has_axis``, ``has_axes``).
"""

import sys as _sys

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.util._type import register_annotation_names

from . import science
from ._measurements import _bars, _dynamics, _spin
from .accessors import BinParticlesAccessor
from .archive import SavedBins
from .arrays import BinsArray, Field1D, Field2D, Field3D
from .axes import BIN_ALGORITHMS, BinAxis, BinAxisAccessor, has_axes, has_axis, register_bin_algorithm

# Register built-ins once the result type and the query service are available.
from .builtins import basic as _basic  # noqa: F401
from .extensions import BinQuery, derived
from .gas_maps import ColumnCoverage
from .images import M20, PSF, Clumps, Gini, ImageClumps, ImagePost, ImageTransform
from .nodes import Bin1D, Bin2D, Bin3D, BinND
from .plot import BinPlotMixin
from .prepared import PreparedSPH, prepare_sph
from .profiles import Fit, FitResult, PeakBar, PeakBarResult, ProfileData, ProfilePost
from .result import Bin1DResult, Bin2DResult, Bin3DResult, BinNDResult, BinsResultEngine, SubBinNDResult
from .sph_render import SphRender
from .statistics import register_pipeline_transform, statistic

# Old pickles name the defining modules of three public measurement functions.
# Alias the existing modules so that no decorators or registrations run twice.
for _kernel in (_bars, _dynamics, _spin):
    _sys.modules[f"{__name__}.{_kernel.__name__.rsplit('.', 1)[1]}"] = _kernel

science.register()
register_node_factory("column_coverage", ColumnCoverage)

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
