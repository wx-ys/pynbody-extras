"""Show registered scalar fields on one axes with disjoint pixel masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np

from pynbodyext.imaging.image import ImageData, RGBImage
from pynbodyext.imaging.registration import check_edges, fixed_unit

from .geometry import check_native
from .layers import Panel, draw_artist
from .layout import _PanelFactory, select_fields
from .regions import owners
from .scales import fit_scales, map_images

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar
    from numpy.typing import ArrayLike

    from .insets import Region
    from .regions import Template
    from .scales import Style

_P = TypeVar("_P", bound=Panel)


@dataclass(frozen=True, eq=False)
class Partition(Generic[_P]):
    """Expose named layers sharing a detector and a single Matplotlib axes.

    Attributes
    ----------
    _layers : dict of Panel
        Registered layers indexed by display ID.
    colorbars : dict[str, Colorbar]
        Optional colour bars, keyed by layer ID.

    See Also
    --------
    partition : Mask the layers by a template or full detector labels.

    Notes
    -----
    Each layer keeps its own scalar normalization fitted before masking. Use the
    layer ID to draw annotations on the same axes. Template rows are ordered from
    the top.

    Examples
    --------
    Compare two registered temperature layers on the same detector.

    >>> from pynbodyext.plot.panels import Partition
    >>> from pynbodyext.plot.panels import partition
    >>> p = partition({"a": image, "b": image}, regions=["ab"])
    >>> assert isinstance(p, Partition) and p["a"].ax is p["b"].ax
    """

    _layers: dict[str, _P]
    colorbars: dict[str, Colorbar] = field(default_factory=dict)

    def __getitem__(self, key: str) -> _P:
        """Return the layer registered under this partition's display key."""
        return self._layers[key]

    @property
    def _reference(self) -> _P:
        return next(iter(self._layers.values()))

    @property
    def ax(self) -> Any:
        """Return the Matplotlib axes shared by all layers of the partition."""
        return self._reference.ax

    @property
    def figure(self) -> Any:
        """Return the figure containing the partition's shared axes."""
        return self.ax.figure

    @property
    def artists(self) -> dict[str, Any]:
        """Map each layer ID to its corresponding Matplotlib artist."""
        return {key: layer.artist for key, layer in self._layers.items()}

    @property
    def indicator(self) -> Any:
        """Return the inset indicator associated with the partition's reference layer."""
        return self._reference.indicator

    def colorbar(
        self, key: str, *, bounds: Region | None = None, cax: Axes | None = None, location: str = "top", **kwargs: Any
    ) -> Colorbar:
        """Bind a layer's artist to an inset in axes fractions or a caller-owned cax."""
        if key in self.colorbars or any(bar.ax is cax for bar in self.colorbars.values()):
            raise ValueError("Use a distinct colour-bar axes once per layer.")
        bar = self[key].colorbar(bounds=bounds, cax=cax, location=location, **kwargs)
        self.colorbars[key] = bar
        return bar

    def labels(self, **kwargs: Any) -> tuple[Any, ...]:
        """Set the shared x, y and title labels."""
        return self._reference.labels(**kwargs)

    def ticks(self, **kwargs: Any) -> Any:
        """Apply tick parameters to the common axes."""
        return self._reference.ticks(**kwargs)

    def text(self, label: str, **kwargs: Any) -> Any:
        """Place text using Panel coordinates, including detector pixels."""
        return self._reference.text(label, **kwargs)

    def box(self, roi: Region, **kwargs: Any) -> Any:
        """Mark a rectangle in the common detector frame."""
        return self._reference.box(roi, **kwargs)

    def aperture(self, radius: Any, **kwargs: Any) -> Any:
        """Mark a physical circle on the common detector."""
        return self._reference.aperture(radius, **kwargs)

    def scalebar(self, length: Any, **kwargs: Any) -> Any:
        """Draw a physical scale using the registered panel units."""
        return self._reference.scalebar(length, **kwargs)

    def inset(
        self, roi: Region, *, bounds: Region | None = None, ax: Axes | None = None, indicator: bool = False
    ) -> Partition[_P]:
        """Zoom the existing composite with its original masks, scales and pixel coordinates."""
        layers: dict[str, _P] = {}
        for key, layer in self._layers.items():
            child = layer.inset(roi, bounds=bounds, ax=ax, indicator=indicator)
            child.artist.set_interpolation("nearest")
            child.artist.set_alpha(layer.artist.get_alpha())
            layers[key] = child
            ax, bounds, indicator = child.ax, None, False
        return Partition(layers)


def _aligned(image: ImageData, base: ImageData) -> ImageData:
    """Draw every layer in the first detector's units without changing its measurements."""
    if image.shape != base.shape or not image.uniform:
        raise ValueError("Partition layers require the same uniform detector grid.")
    if image is base:
        return image
    check_edges(image, (base.x_edges, base.y_edges), (base.x_units, base.y_units), base.conversion_context)
    unit = image.units
    if image.conversion_context != base.conversion_context:
        unit = fixed_unit(unit, image.conversion_context)
    return base.with_data(image.data, units=unit, label=image.label, ops=image.ops)


def partition(
    images: Mapping[str, ImageData | RGBImage],
    *,
    regions: Template | None = None,
    labels: ArrayLike | None = None,
    fields: Sequence[str] | Mapping[str, str] | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    style: Style | None = None,
    styles: Mapping[str, Style] | None = None,
    shared: bool = False,
    scale_groups: Sequence[Sequence[str]] | None = None,
    unit: Any = None,
    units: Mapping[str, Any] | None = None,
) -> Partition[Panel]:
    """Draw one scalar field per pixel of a common uniform detector.

    Parameters
    ----------
    images : Mapping[str, ImageData | RGBImage]
        Registered scalar or RGB images keyed by field name.
    regions : Template | None, optional
        Named template rows read from top to bottom. Choose this or labels.
    labels : ArrayLike | None, optional
        Full-resolution panel IDs in [y, x] order.
    fields : sequence or mapping, optional
        Field names or a mapping from panel IDs to measured field names.
    ax : Axes, optional
        Existing Matplotlib axes. Omit to create axes.
    figsize : tuple[float, float] | None, optional
        Figure dimensions in inches.
    style : Style | None, optional
        Common image drawing options.
    styles : Mapping[str, Style] | None, optional
        Per-panel settings keyed by panel ID.
    shared : bool, default False
        Share a scale across all compatible panels.
    scale_groups : Sequence[Sequence[str]] | None, optional
        Separate sets of panel IDs sharing limits and normalization.
    unit : Unit or str, optional
        Target display unit for compatible layers.
    units : Mapping[str, Any] | None, optional
        Per-panel display units by ID.

    Returns
    -------
    Partition
        One Matplotlib axes with an addressable Panel per layer.

    See Also
    --------
    draw : Place fields on separate axes.

    Notes
    -----
    Supply a top-to-bottom template such as regions=["DDDD", "DGGD",
    "TGGB", "TTBB"] or a full-resolution [y, x] array of string labels.
    Each selected layer must occur. All maps must be in the same frame.
    The display fits scales to the entire selected fields before masking.
    Use view.colorbar(key, bounds=...) for an inset or pass cax explicitly.

    Check physical registration before combining maps. Full-resolution labels use
    [y, x] order. Colour limits are determined on each full scalar image before
    region masks hide any pixels.

    Examples
    --------
    Show a measured temperature and its box average on opposite sides of one
    detector.

    >>> from pynbodyext.plot.panels import partition
    >>> p = partition({"a": image, "b": image.process.smooth.box(size=3)}, regions=["ab"])
    >>> assert p["a"].ax is p["b"].ax
    """
    return _partition_selected(
        images,
        select_fields(images, fields),
        Panel,
        regions=regions,
        labels=labels,
        ax=ax,
        figsize=figsize,
        style=style,
        styles=styles,
        shared=shared,
        scale_groups=scale_groups,
        unit=unit,
        units=units,
    )


def _partition_selected(
    images: Mapping[str, ImageData | RGBImage],
    selection: Mapping[str, str],
    panel: _PanelFactory[_P],
    *,
    regions: Template | None,
    labels: ArrayLike | None,
    ax: Axes | None,
    figsize: tuple[float, float] | None,
    **scaling: Any,
) -> Partition[_P]:
    """Fit each selected field before applying the detector masks."""
    layers_by_id = {}
    for key, name in selection.items():
        image = images[name]
        if not isinstance(image, ImageData):
            raise TypeError("Partition layers require scalar ImageData.")
        layers_by_id[key] = image
    if ax is not None:
        if figsize is not None:
            raise ValueError("Choose either ax or figsize.")
        check_native({"map": ax}, {})
    first = next(iter(selection))
    ids = owners(layers_by_id[first].shape, set(selection), regions, labels)
    scales = fit_scales(layers_by_id, **scaling)
    by_id = {key: scale for scale in scales for key in scale.images}
    displayed = {key: by_id[key].images[key] for key in selection}
    aligned = map_images(displayed, lambda image: _aligned(image, displayed[first]))
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    layers = {}
    for key, name in selection.items():
        scale = by_id[key]
        image = aligned[key]
        artist = draw_artist(
            ax, image, scale.cmap, scale.norm, interpolation="nearest", alpha=(ids == key).astype(np.float32)
        )
        layers[key] = panel(ax, artist, image, name, images)
    return Partition(layers)
