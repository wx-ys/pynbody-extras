"""Type aliases for the image layer, and the runtime half of its annotations.

The vocabulary the annotations use, so a signature reads as what it accepts rather
than as ``Any``: a *map* can be an image, a binned array or a plain array; a *mask*
can be any of those or nothing; a *kernel width* is a number, a pynbody unit or a
``(y, x)`` pair; an *artist* is anything a drawing method returns, which is also
what a colour bar can describe.

The annotations are strings deferred to check time (PEP 563), so a module that
writes ``MapLike`` does not have to import ``ImageData`` for Python to run — which
is what keeps the layer's import light: the drawing stack is imported when you
draw, and the calculator when you bin.  ``typing.get_type_hints``, and the
documentation, validation and plugin tools built on it, resolve those strings
against the globals of the module that wrote them, so a bare call raises
``NameError`` for the deferred names; :func:`resolve_type_hints` is the supported
way to resolve them, and it is what the layer's own tests use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias, Union

from numpy.typing import ArrayLike

from pynbodyext.imaging.image._types import KernelWidth, MapLike, MaskLike
from pynbodyext.util._type import UnitLike, annotation_names

if TYPE_CHECKING:
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.colorbar import Colorbar
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage


__all__ = ["Artist", "KernelWidth", "MapLike", "MaskLike", "UnitLike", "resolve_type_hints"]

#: Anything the drawing methods return, and so anything a colour bar can describe:
#: an image, a mesh, a contour set, a scatter collection or a bar — or a bare
#: ``ScalarMappable`` (a colour scale with nothing drawn, as ``compose`` uses).
Artist: TypeAlias = Union["AxesImage", "QuadMesh", "ContourSet", "PathCollection", "Colorbar", "ScalarMappable"]


def annotation_namespace() -> dict[str, object]:
    """Every name the layer's annotations use, resolved to the object it means.

    Importing this imports what the annotations name — matplotlib's artist classes,
    which is exactly what the layer defers until you draw.  The binned-result types
    the layer's annotations also mention are *not* imported here: the binning layer
    registers those names through
    :func:`pynbodyext.util._type.register_annotation_names`, so this module keeps no
    dependency on the calculator layer (ADR-0004).  A consumer that wants the hints
    pays the import cost here; see :func:`resolve_type_hints`.

    Returns
    -------
    dict of str to object
        The vocabulary, ready to hand to :func:`typing.get_type_hints`.
    """
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import Colormap, Normalize
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.typing import ColorType
    from mpl_toolkits.axes_grid1.axes_divider import AxesDivider

    from pynbodyext.imaging._display import DisplayOps
    from pynbodyext.imaging.image.adaptive import AdaptiveMap, AdaptiveOps
    from pynbodyext.imaging.image.data import ImageData
    from pynbodyext.imaging.image.noise import NoiseOps
    from pynbodyext.imaging.image.ops import ImageDataView, ImageOp, ImageOps, ProcessOps
    from pynbodyext.imaging.image.psf import PsfOps
    from pynbodyext.imaging.image.smooth import SmoothOps
    from pynbodyext.imaging.volume import RenderResult

    from .compose import ComposeOps, MapStyle

    namespace: dict[str, object] = {
        "AdaptiveMap": AdaptiveMap,
        "AdaptiveOps": AdaptiveOps,
        "ArrayLike": ArrayLike,
        "Artist": Artist,
        "Axes": Axes,
        "AxesDivider": AxesDivider,
        "AxesImage": AxesImage,
        "Callable": Callable,
        "ColorType": ColorType,
        "Colorbar": Colorbar,
        "Colormap": Colormap,
        "ComposeOps": ComposeOps,
        "ContourSet": ContourSet,
        "DisplayOps": DisplayOps,
        "RenderResult": RenderResult,
        "ImageData": ImageData,
        "ImageDataView": ImageDataView,
        "ImageOp": ImageOp,
        "ImageOps": ImageOps,
        "KernelWidth": KernelWidth,
        "Line2D": Line2D,
        "MapLike": MapLike,
        "MapStyle": MapStyle,
        "MaskLike": MaskLike,
        "NoiseOps": NoiseOps,
        "Normalize": Normalize,
        "PathCollection": PathCollection,
        "ProcessOps": ProcessOps,
        "PsfOps": PsfOps,
        "QuadMesh": QuadMesh,
        "ScalarMappable": ScalarMappable,
        "Sequence": Sequence,
        "SmoothOps": SmoothOps,
        "UnitLike": UnitLike,
    }
    namespace.update(annotation_names())
    return namespace


def resolve_type_hints(obj: object) -> dict[str, object]:
    """``typing.get_type_hints`` for anything this layer annotates.

    Parameters
    ----------
    obj : object
        Anything the layer annotates: a function, a method, a property's getter, a
        class, or the bridge's ``BinsArray.image``.

    Returns
    -------
    dict of str to object
        Annotation name to the type it means.

    See Also
    --------
    draw_image : Inspect the plotting boundary for measured images.

    Notes
    -----
    A bare ``typing.get_type_hints`` resolves an annotation against the globals of
    the module that wrote it, and these annotations deliberately name types those
    modules do not import: the image composes the views and the views import the
    image, and the calculator bridge names ``BinNDResult``/``BinsArray``/``BinAxis``.
    This resolves against the module's own globals *plus*
    :func:`annotation_namespace`, so every annotation of the layer and of its
    calculator bridge comes out as a real type.

    Runtime resolution can load plotting types. Evaluate annotations only for
    trusted callables. Importing the numerical image class alone can leave
    Matplotlib unloaded.

    Examples
    --------
    Resolve the public drawing function to its numerical image class.

    >>> from pynbodyext.plot.image import resolve_type_hints
    >>> from pynbodyext.plot.image.display import draw_image
    >>> from pynbodyext.imaging.image import ImageData
    >>> assert resolve_type_hints(draw_image)["image"] is ImageData
    """
    import sys
    import typing

    module = sys.modules.get(getattr(obj, "__module__", None) or "")
    globalns = dict(vars(module)) if module is not None else {}
    globalns.update(annotation_namespace())
    return typing.get_type_hints(obj, globalns=globalns, localns=globalns)
