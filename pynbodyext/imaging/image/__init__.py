"""Measured scalar maps, pre-coloured images, geometry and numerical operations.

The image array is indexed by row and column. ImageData owns the conversion
from a binned grid. Display operations load the plotting adapter on demand.
"""

from pynbodyext.util._image_views import image_views as _image_views
from pynbodyext.util._type import register_annotation_names

from ._lic_cache import LICCache
from ._types import MaskLike
from .adaptive import AdaptiveMap, adaptive_bin_map, adaptive_map_from_bins
from .data import OPERATIONS, ImageData, ImageOp, as_image, register_ops
from .isophote_profile import Isophote, IsophoteList
from .kinemetry_profile import KinemetryProfile, KinemetryRing
from .lic import line_integral_convolution
from .noise import add_noise, add_poisson_noise
from .ops import ImageDataView, ImageOps
from .psf import convolve_psf, deconvolve_psf, gaussian_psf, normalize_psf, richardson_lucy, wiener_deconvolve
from .rgb import RGBImage
from .smooth import STRETCHES, box_smooth, downsample, gaussian_smooth, median_filter, normalize
from .uflic import unsteady_line_integral_convolution

# ImageData depends on the view classes. Publish its annotation names once
# the views and the concrete class have both finished loading.
register_annotation_names(ImageData=ImageData, MaskLike=MaskLike)
_image_views.ready()

__all__ = [
    "AdaptiveMap",
    "ImageData",
    "ImageDataView",
    "ImageOp",
    "ImageOps",
    "Isophote",
    "IsophoteList",
    "KinemetryProfile",
    "KinemetryRing",
    "LICCache",
    "OPERATIONS",
    "RGBImage",
    "STRETCHES",
    "add_noise",
    "add_poisson_noise",
    "as_image",
    "adaptive_bin_map",
    "adaptive_map_from_bins",
    "box_smooth",
    "convolve_psf",
    "deconvolve_psf",
    "downsample",
    "gaussian_psf",
    "gaussian_smooth",
    "line_integral_convolution",
    "median_filter",
    "normalize",
    "normalize_psf",
    "register_ops",
    "richardson_lucy",
    "unsteady_line_integral_convolution",
    "wiener_deconvolve",
]
