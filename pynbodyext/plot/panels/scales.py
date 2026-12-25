"""Fit a single display scale per group in a common unit and cosmological frame."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.registration import converted_pixels, fixed_unit
from pynbodyext.plot.image import MapStyle, get_cmap
from pynbodyext.plot.image.cmaps import norm_from_stretch
from pynbodyext.plot.image.compose import as_map_style

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pynbodyext.plot.image import ImageData

Style = str | dict[str, Any] | MapStyle


def map_images(images: Mapping[str, ImageData], transform: Callable[[ImageData], ImageData]) -> dict[str, ImageData]:
    """Prepare repeated references once per group while retaining every panel's sample weight."""
    prepared = {id(image): image for image in images.values()}
    for key, image in prepared.items():
        prepared[key] = transform(image)
    return {name: prepared[id(image)] for name, image in images.items()}


def convert(image: ImageData, unit: Any, context: dict[str, float]) -> ImageData:
    """Change the value scale only. Keep the original detector units and context."""
    data = converted_pixels(image, unit, context)
    if context != image.conversion_context:
        # A common comoving unit belongs to the first epoch. The detector
        # still belongs to this image, so bind only the value unit.
        unit = fixed_unit(unit, context)
    if data is image.data and image.units == unit:
        return image
    return image.with_data(data, units=unit)


def _colors(style: Style | None, data: np.ndarray) -> tuple[Any, Any]:
    from matplotlib.colors import LogNorm

    spec = as_map_style(style)
    cmap = get_cmap(spec.cmap)
    if spec.bad is not None:
        bad: Any = spec.bad
        cmap = cmap.with_extremes(bad=bad)
    if spec.stretch == "hist":
        raise ValueError("Use an invertible stretch for a quantitative panel.")
    if spec.norm is None:
        low, high = spec.limits(data)
        if not np.isfinite([low, high]).all() or high < low:
            raise ValueError("Use finite, increasing colour limits.")
        if spec.stretch != "linear" and low == high:
            # FuncNorm captures the span when built. A later colour bar cannot repair a zero span.
            if spec.vmin is not None and spec.vmax is not None:
                raise ValueError("A stretched colour scale requires increasing limits.")
            pad = abs(low) * 0.1 or 0.1
            if spec.vmin is None:
                low -= pad
            if spec.vmax is None:
                high += pad
        return cmap, norm_from_stretch(spec.stretch, vmin=low, vmax=high)
    valid = data[np.isfinite(data)]
    norm = deepcopy(spec.norm_for(valid))
    auto_low = spec.vmin is None and norm.vmin is None
    auto_high = spec.vmax is None and norm.vmax is None
    if isinstance(norm, LogNorm):
        valid = valid[valid > 0]
    if spec.percentiles is not None:
        norm.vmin, norm.vmax = spec.limits(valid)
    else:
        if spec.vmin is not None:
            norm.vmin = spec.vmin
        if spec.vmax is not None:
            norm.vmax = spec.vmax
        if isinstance(norm, LogNorm) and valid.size == 0 and (norm.vmin is None or norm.vmax is None):
            raise ValueError("A logarithmic scale requires positive samples or explicit limits.")
        norm.autoscale_None(valid)
    if norm.vmin is None or norm.vmax is None or not np.isfinite([norm.vmin, norm.vmax]).all():
        raise ValueError("Use finite colour limits.")
    if isinstance(norm, LogNorm) and norm.vmin <= 0:
        raise ValueError("A logarithmic scale requires positive limits.")
    if isinstance(norm, LogNorm) and norm.vmin == norm.vmax:
        # A constant field needs a drawable range. Never move an explicit bound.
        if auto_low:
            norm.vmin /= 1.1
        if auto_high:
            norm.vmax *= 1.1
        if norm.vmin == norm.vmax:
            raise ValueError("A logarithmic scale requires increasing limits.")
    if norm.vmax < norm.vmin:
        raise ValueError("Use increasing colour limits.")
    return cmap, norm


@dataclass(frozen=True, eq=False)
class Scale:
    """One norm and colour map fitted to all members in display units."""

    images: dict[str, ImageData]
    cmap: Any
    norm: Any


def _groups(
    images: Mapping[str, ImageData], shared: bool, scale_groups: Sequence[Sequence[str]] | None
) -> list[tuple[str, ...]]:
    if shared:
        if scale_groups is not None:
            raise ValueError("Choose shared=True or explicit scale_groups.")
        return [tuple(images)] if images else []
    groups: list[tuple[str, ...]] = []
    remaining = set(images)
    for group in scale_groups or ():
        if isinstance(group, str) or not group:
            raise ValueError("Each scale group must list at least one panel ID.")
        for name in group:
            if name not in remaining:
                raise ValueError(f"Unknown or repeated panel ID in scale groups: {name!r}.")
            remaining.remove(name)
        groups.append(tuple(group))
    groups.extend((name,) for name in images if name in remaining)
    return groups


def fit_scales(
    images: Mapping[str, ImageData],
    *,
    style: Style | None,
    styles: Mapping[str, Style] | None,
    shared: bool,
    scale_groups: Sequence[Sequence[str]] | None,
    unit: Any,
    units: Mapping[str, Any] | None,
) -> list[Scale]:
    """Resolve group membership, conversions and all conflicting settings before allocating axes."""
    styles, units = styles or {}, units or {}
    if not styles.keys() <= images.keys() or not units.keys() <= images.keys():
        raise ValueError("Supply styles and units only for displayed panel IDs.")
    scales = []
    for group in _groups(images, shared, scale_groups):
        specs = [as_map_style(styles[k]) for k in group if k in styles]
        targets = [units[k] for k in group if k in units]
        if any(spec != specs[0] for spec in specs[1:]) or any(u != targets[0] for u in targets[1:]):
            raise ValueError(f"Conflicting styles or units in scale group {group}.")
        first = images[group[0]]
        visible = {k: images[k] for k in group}
        target = targets[0] if targets else unit
        if target is not None or len(group) > 1:
            target = first.units if target is None else target
            visible = map_images(visible, partial(convert, unit=target, context=first.conversion_context))
        arrays = [image.data.ravel() for image in visible.values()]
        data = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
        cmap, norm = _colors(specs[0] if specs else style, data)
        scales.append(Scale(visible, cmap, norm))
    return scales
