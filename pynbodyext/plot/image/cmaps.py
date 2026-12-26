"""Colour maps, source credits and local colour choices for image display.

Use :class:`ColorScheme` to share names across figures, :data:`CMAPS` to
browse the curated maps and :func:`get_cmap` to resolve any registered name.
The optional image extra supplies the original yt maps under ``cmyt.*``.

The headline entry is :data:`sauron_cmap` — the **SAURON colormap**: black → blue
→ cyan → green → yellow → red → light grey, with green on zero.  It is the map
used for the stellar velocity fields of the SAURON and ATLAS³D integral-field
surveys. Choose symmetric limits to put zero at the midpoint::

    ax.imshow(velocity_map, cmap="sauron", vmin=-200, vmax=200)

Source and citation
-------------------
The colours are Michele Cappellari & Eric Emsellem's SAURON colormap (Leiden,
10 July 2001).  :data:`SAURON_POSITIONS` and :data:`SAURON_RGB` below are that published
table verbatim — eleven control points — and the map is built from them exactly as
the reference implementation does, so the two look-up tables are identical (a test
asserts it whenever ``plotbin`` is installed).

The reference implementation is ``plotbin/sauron_colormap.py`` (Copyright (C)
2014-2024 Michele Cappellari, https://purl.org/cappellari, PyPI ``plotbin``), which
registers the map with matplotlib as ``sauron``/``sauron_r``.  If that package has
registered them first, :func:`register_cmap` keeps its entry rather than ours — the
colours are the same either way, so ``cmap="sauron"`` is unambiguous.  To cite the
map in a publication, credit Cappellari & Emsellem's SAURON colormap and the
SAURON/ATLAS³D kinematic figures it comes from.

Note that a 256-entry look-up table samples the control points approximately: the
table is exact in the continuous definition, and matplotlib interpolates it onto
``N`` levels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Self, cast, overload

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize

from pynbodyext.imaging.image.smooth import normalize, stretch_functions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.typing import ColorType
    from numpy.typing import ArrayLike

__all__ = [
    "CMAPS",
    "SAURON_POSITIONS",
    "SAURON_RGB",
    "CmapInfo",
    "ColorScheme",
    "as_norm",
    "cmap_from_colors",
    "cmap_info",
    "get_cmap",
    "is_log_norm",
    "norm_from_stretch",
    "register_cmap",
    "sauron_cmap",
    "sauron_cmap_r",
    "to_rgba",
    "vel_cmap",
    "vel_cmap_r",
]


@dataclass(frozen=True)
class CmapInfo:
    """Intended use, design credit and reference for one named colour map.

    Attributes
    ----------
    kind : Literal['sequential', 'diverging', 'cyclic', 'kinematic']
        Palette family describing the suitable data topology.
    usage : str
        Suggested quantity and related display convention.
    source : str
        Design credit or upstream package.
    url : str
        Reference for the palette design.

    See Also
    --------
    cmap_info : Look up the metadata by catalogue name.

    Notes
    -----
    The suggested quantity guides palette choice. Select limits and normalization
    on the artist. Reversed palettes retain the original design credit.

    Examples
    --------
    Read the design category for signed line-of-sight velocities.

    >>> from pynbodyext.plot.image.cmaps import CmapInfo
    >>> from pynbodyext.plot.image.cmaps import cmap_info
    >>> info = cmap_info("sauron")
    >>> assert isinstance(info, CmapInfo) and info.kind == "kinematic"
    """

    kind: Literal["sequential", "diverging", "cyclic", "kinematic"]
    usage: str
    source: str
    url: str


_AREPO = "https://github.com/dnelson/ArepoVTK/blob/10b14c15fd864f01fcf1f3af893f8c740163f61f/colortables/"
_CUBEHELIX = "D. A. Green (2011), Cubehelix with Dylan Nelson's ArepoVTK parameters"
_CMYT = "https://github.com/yt-project/cmyt/blob/v2.0.4/cmyt/colormaps/"
_MPL = "https://matplotlib.org/stable/users/explain/colors/colormaps.html"
_VIRIDIS = "Matplotlib, Stéfan van der Walt and Nathaniel Smith"

# Base names only. Keep optional maps discoverable even in a core installation.
CMAPS = MappingProxyType(
    {
        "sauron": CmapInfo(
            "kinematic",
            "Line-of-sight velocity with symmetric limits",
            "Michele Cappellari and Eric Emsellem (Leiden, 10 July 2001), plotbin/sauron_colormap.py",
            "https://pypi.org/project/plotbin/",
        ),
        "arepo_cubehelix": CmapInfo("sequential", "Density or intensity", _CUBEHELIX, _AREPO + "cubehelix_1.tbl"),
        "arepo_cubehelix_50": CmapInfo(
            "sequential", "Density with a brighter low end", _CUBEHELIX, _AREPO + "cubehelix_1_50.tbl"
        ),
        "cmyt.arbre": CmapInfo("sequential", "Gas density", "Nathan Goldbaum, yt / cmyt", _CMYT + "arbre.py"),
        "cmyt.dusk": CmapInfo(
            "sequential", "Dark-background projections", "Cameron Hummels, yt / cmyt", _CMYT + "dusk.py"
        ),
        "cmyt.kelp": CmapInfo("sequential", "Column density", "John ZuHone, yt / cmyt", _CMYT + "kelp.py"),
        "cmyt.xray": CmapInfo(
            "sequential",
            "X-ray surface brightness",
            "yt / cmyt variant of a map used by Maxim Markevitch",
            _CMYT + "xray.py",
        ),
        "twilight_shifted": CmapInfo(
            "cyclic",
            "Phase or azimuth over one period",
            "Bastian Bechtold's Twilight, shifted in Matplotlib and used by Topsy",
            _MPL,
        ),
        "RdBu": CmapInfo(
            "diverging", "Signed residuals", "Cynthia Brewer, ColorBrewer via Matplotlib", "https://colorbrewer2.org/"
        ),
        "inferno": CmapInfo("sequential", "Temperature or X-ray brightness", _VIRIDIS, _MPL),
        "magma": CmapInfo("sequential", "Surface density", _VIRIDIS, _MPL),
        "viridis": CmapInfo("sequential", "Velocity dispersion", _VIRIDIS, _MPL),
        "cividis": CmapInfo(
            "sequential",
            "Depth",
            "Nuñez, Anderton and Renslow (2018) via Matplotlib",
            "https://doi.org/10.1371/journal.pone.0199239",
        ),
    }
)


def cmap_info(name: str) -> CmapInfo:
    """Retrieve the usage and design credit for a catalogue colour map.

    Parameters
    ----------
    name : str
        Catalogue key, optionally suffixed by '_r' for a reversed map.

    Returns
    -------
    CmapInfo
        Usage, palette family, design credit and reference URL.

    See Also
    --------
    get_cmap : Resolve the actual colours for a Matplotlib artist.

    Notes
    -----
    Raises ``KeyError`` for names outside :data:`CMAPS`. Additional registered
    Matplotlib maps are still usable through :func:`get_cmap`.

    Examples
    --------
    Confirm that reversing a palette preserves its provenance.

    >>> from pynbodyext.plot.image.cmaps import cmap_info
    >>> assert cmap_info("sauron_r") == cmap_info("sauron")
    """
    return CMAPS[name.removesuffix("_r")]


@dataclass(frozen=True, kw_only=True)
class ColorScheme:
    """Reusable map names and annotation colours for one project or figure.

    Attributes
    ----------
    density : str, default 'arepo_cubehelix'
        Map for positive densities or intensities.
    temperature : str, default 'inferno'
        Map for temperature.
    velocity : str, default 'sauron'
        Diverging or kinematic map for signed velocities.
    dispersion : str, default 'viridis'
        Map for nonnegative velocity dispersion.
    depth : str, default 'cividis'
        Map for camera depth.
    residual : str, default 'RdBu_r'
        Diverging map for signed residuals.
    phase : str, default 'twilight_shifted'
        Cyclic map for angles over one period.
    xray : str, default 'inferno'
        Map for X-ray intensity.
    background : str, default '#0e1724'
        Canvas background colour.
    foreground : str, default '#f5f8ff'
        Primary text colour.
    muted : str, default '#bfcede'
        Secondary annotation colour.
    accent : str, default '#76f0df'
        Highlight colour for markers.

    See Also
    --------
    get_cmap : Resolve a palette name for drawing.

    Notes
    -----
    Pass the selected map name to ``cmap=`` and annotation colours to Matplotlib.
    Choose limits and normalization separately on the artist or MapStyle.
    The dark background, text and muted labels follow examples/viz_arepo.py.
    The accent comes from examples/viz_mesh.py.

    Reusing a palette does not synchronize the numerical limits across
    observations. Also choose a shared scale and compatible units for comparisons.

    Examples
    --------
    Customize density and highlight colours while retaining the velocity palette.

    >>> from pynbodyext.plot.image.cmaps import ColorScheme
    >>> from pynbodyext.plot.image.cmaps import get_cmap
    >>> colors = ColorScheme(density="magma", accent="gold")
    >>> assert get_cmap(colors.velocity).name == "sauron" and colors.density == "magma"
    """

    density: str = "arepo_cubehelix"
    temperature: str = "inferno"
    velocity: str = "sauron"
    dispersion: str = "viridis"
    depth: str = "cividis"
    residual: str = "RdBu_r"
    phase: str = "twilight_shifted"
    xray: str = "inferno"
    background: str = "#0e1724"
    foreground: str = "#f5f8ff"
    muted: str = "#bfcede"
    accent: str = "#76f0df"

    def __post_init__(self) -> None:
        for field in ("density", "temperature", "velocity", "dispersion", "depth", "residual", "phase", "xray"):
            name = getattr(self, field)
            if not isinstance(name, str):
                raise TypeError(f"{field} requires a colour map name.")
            get_cmap(name)
        for field in ("background", "foreground", "muted", "accent"):
            color = getattr(self, field)
            if not isinstance(color, str) or not mcolors.is_color_like(color):
                raise ValueError(f"Invalid {field} colour {color!r}.")

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load one project's colours from a UTF-8 JSON object.

        Parameters
        ----------
        path : str or Path
            File containing colour scheme field names and string values.

        Returns
        -------
        ColorScheme
            A validated scheme with defaults for omitted fields.

        Examples
        --------
        >>> colors = ColorScheme.from_json("examples/colors.json")  # doctest: +SKIP
        """
        settings = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError("A colour scheme must be a JSON object.")
        return cls(**settings)


#: Matplotlib scale names accepted where a norm is expected (``norm="log"`` and
#: friends), mapped to the matching public norm class — the ones this matplotlib
#: has.  Anything more exotic — a ``PowerNorm`` with a custom exponent, say — has to
#: be passed as an instance.
_NAMED_NORMS: dict[str, type[matplotlib.colors.Normalize]] = {
    name: getattr(mcolors, class_name)
    for name, class_name in (
        ("linear", "Normalize"),
        ("log", "LogNorm"),
        ("symlog", "SymLogNorm"),
        ("logit", "LogitNorm"),  # matplotlib >= 3.9
        ("asinh", "AsinhNorm"),
    )
    if hasattr(mcolors, class_name)
}


@overload
def as_norm(norm: None) -> None: ...


@overload
def as_norm(norm: Normalize | str) -> Normalize: ...


def as_norm(norm: Normalize | str | None) -> Normalize | None:
    """Resolve a Matplotlib scale name or existing normalization object.

    Parameters
    ----------
    norm : str, matplotlib.colors.Normalize or None
        The scale to resolve.

    Returns
    -------
    matplotlib.colors.Normalize or None
        The same instance when one was given, an equivalent instance for a known
        name, and ``None`` unchanged.

    Raises
    ------
    ValueError
        If a string is not the name of a scale this layer knows.

    See Also
    --------
    is_log_norm : Identify a logarithmic scale before drawing contours.

    Notes
    -----
    Matplotlib lets ``norm=`` be a string (``"log"``, ``"symlog"``, ``"linear"``, …)
    as well as a ``Normalize`` instance, and plotting code uses both.  This layer
    needs an instance: it has to know whether the scale is logarithmic (to space
    contour levels geometrically) and it has to apply the norm itself when mapping
    values to colours.

    Named symlog uses a linear threshold of one data unit. Pass a SymLogNorm
    instance to choose a different threshold. The artist supplies the data
    range. For log scales select positive finite values before fitting limits.

    Examples
    --------
    Use a decade scale with a midpoint one decade above unity.

    >>> from pynbodyext.plot.image.cmaps import as_norm
    >>> import numpy as np
    >>> norm = as_norm("log")
    >>> assert np.allclose(norm([1, 10, 100]), [0, 0.5, 1])
    """
    if norm is None or not isinstance(norm, str):
        return norm
    try:
        return mcolors.SymLogNorm(linthresh=1.0) if norm == "symlog" else _NAMED_NORMS[norm]()
    except KeyError:
        raise ValueError(
            f"Unknown colour scale {norm!r}; pass one of {', '.join(_NAMED_NORMS)} "
            "or a matplotlib.colors.Normalize instance."
        ) from None


def is_log_norm(norm: Normalize | str | None) -> bool:
    """Recognize logarithmic normalization from a scale name or a Matplotlib object.

    Parameters
    ----------
    norm : Normalize | str | None
        Normalization instance, scale name or None for no explicit scale.

    Returns
    -------
    bool
        True for the log scale name or an instance of LogNorm.

    See Also
    --------
    as_norm : Construct the normalization from a scale name.

    Notes
    -----
    A symmetric logarithmic scale allows a linear core around zero. It does not use
    positive-only logarithmic contour levels.

    Examples
    --------
    Distinguish ordinary log and symmetric log scales.

    >>> from pynbodyext.plot.image.cmaps import is_log_norm
    >>> assert is_log_norm("log") and not is_log_norm("symlog")
    """
    return norm == "log" or isinstance(norm, mcolors.LogNorm)


#: Positions of the SAURON control points, from the published table (``x/255``).
#: The table is symmetric about ``0.5`` (green, the zero of the velocity field):
#: ``(1 - x)[::-1] - x == 0``.
SAURON_POSITIONS = np.array([0, 42.5, 85, 105, 117.5, 127.5, 137.5, 150, 170, 212.5, 255]) / 255.0

#: Red, green and blue values at :data:`SAURON_POSITIONS` — Cappellari & Emsellem's
#: SAURON colormap table, as distributed in ``plotbin`` (see the module docstring).
#: Black at the negative end, light grey (0.9) at the positive end, green on zero.
SAURON_RGB = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.4, 0.85, 1.0],
        [0.5, 1.0, 1.0],
        [0.3, 1.0, 0.7],
        [0.0, 0.9, 0.0],
        [0.7, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.85, 0.0],
        [1.0, 0.0, 0.0],
        [0.9, 0.9, 0.9],
    ]
)


def cmap_from_colors(
    name: str, colors: Sequence[ColorType], positions: Sequence[float] | None = None, *, N: int = 256
) -> LinearSegmentedColormap:
    """Build a :class:`~matplotlib.colors.LinearSegmentedColormap` from stops.

    Parameters
    ----------
    name : str
        Name of the colour map.
    colors : sequence
        Colours, anything matplotlib accepts (hex strings, RGB tuples, names).
    positions : sequence of float, optional
        One position in ``[0, 1]`` per colour, non-decreasing.  Defaults to
        evenly spaced stops.
    N : int, default: 256
        Number of look-up table entries.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        The colour map (not registered; use :func:`register_cmap`).

    See Also
    --------
    register_cmap : Make the returned palette available by name.

    Notes
    -----
    Control points interpolate colour channels on a normalized coordinate. The
    lookup table discretizes that ramp. Data limits and physical units belong to
    the artist.

    Examples
    --------
    Inspect the endpoints of a two-colour intensity ramp.

    >>> from pynbodyext.plot.image import cmap_from_colors
    >>> import numpy as np
    >>> c = cmap_from_colors("brightness", ["black", "white"])
    >>> assert np.allclose(c(0.0)[:3], 0) and np.allclose(c(1.0)[:3], 1)
    """
    color_list = [mcolors.to_rgba(color) for color in colors]
    if positions is None:
        position_array = np.linspace(0.0, 1.0, len(color_list))
    else:
        position_array = np.asarray(positions, dtype=float)
    if position_array.size != len(color_list):
        raise ValueError(f"positions must hold one entry per colour ({len(color_list)}), got {position_array.size}.")
    if position_array[0] < 0.0 or position_array[-1] > 1.0 or np.any(np.diff(position_array) < 0.0):
        raise ValueError("positions must be non-decreasing and inside [0, 1].")
    return LinearSegmentedColormap.from_list(name, list(zip(position_array, color_list, strict=True)), N=N)


def register_cmap(cmap: Colormap, name: str | None = None, *, overwrite: bool = False) -> Colormap:
    """Register a colour map by name in Matplotlib's process-wide catalogue.

    Parameters
    ----------
    cmap : Colormap
        Matplotlib colormap or registered name.
    name : str | None, optional
        Override the object's own registry name.
    overwrite : bool, default False
        Replace an existing registration under this name.

    Returns
    -------
    matplotlib.colors.Colormap
        The colour map passed in, for chaining.

    See Also
    --------
    get_cmap : Retrieve a registered name.

    Notes
    -----
    Registering an already-known name is a no-op unless *overwrite* is set, which
    keeps module re-imports (and repeated test runs) harmless.

    Registration changes the Matplotlib registry for this Python process. Use a
    unique name for a new palette. The separate usage catalogue stays fixed.

    Examples
    --------
    Reuse an existing registration without replacing it.

    >>> from pynbodyext.plot.image.cmaps import register_cmap
    >>> from pynbodyext.plot.image import get_cmap
    >>> c = get_cmap("sauron")
    >>> assert register_cmap(c) is c
    """
    try:
        matplotlib.colormaps.register(cmap, name=name or cmap.name, force=overwrite)
    except ValueError:
        if overwrite:
            raise
    return cmap


def norm_from_stretch(
    stretch: str = "linear", *, vmin: float, vmax: float, asinh_a: float = 10.0
) -> matplotlib.colors.Normalize:
    """Match an invertible display stretch to a Matplotlib colour-bar scale.

    Parameters
    ----------
    stretch : {"linear", "sqrt", "log", "asinh", "hist"}, default: "linear"
        The display stretch, as in
        :func:`~pynbodyext.imaging.image.smooth.normalize`.
    vmin, vmax : float
        Limits the stretch was applied over.
    asinh_a : float, default: 10.0
        Softening parameter of the ``"asinh"`` stretch.

    Returns
    -------
    matplotlib.colors.Normalize
        A ``FuncNorm`` for the invertible stretches, and a plain ``Normalize`` for
        ``"linear"`` and for ``"hist"`` — the latter equalises over the whole image,
        so no per-value scale can represent it (stretch the image with
        ``display.normalize`` first if the bar must match exactly).

    See Also
    --------
    to_rgba : Apply the matched palette and stretch to the image.

    Notes
    -----
    Drawing a stretched image with the matching norm is what makes its colour bar
    tell the truth: without it a ``stretch="log"`` image would be labelled by a
    linear scale, and the ticks would sit where the colours are not.

    For an invertible stretch, convert physical values to unit coordinates before
    applying the transform. Histogram equalization has no corresponding pointwise
    inverse and needs an empirical colour key.

    Examples
    --------
    Place the value 11 halfway along a square-root scale from 10 to 14.

    >>> from pynbodyext.plot.image.cmaps import norm_from_stretch
    >>> import numpy as np
    >>> n = norm_from_stretch("sqrt", vmin=10, vmax=14)
    >>> assert np.isclose(n(11), 0.5) and np.isclose(n.inverse(0.5), 11)
    """
    functions = stretch_functions(stretch, asinh_a=asinh_a)
    if functions is None or stretch == "linear":
        return mcolors.Normalize(vmin=vmin, vmax=vmax)
    forward, inverse = functions
    endpoints = np.asarray(forward(np.array([0.0, 1.0])), dtype=float)
    if not np.all(np.isfinite(endpoints)) or not np.all(np.isfinite(inverse(endpoints))):
        return mcolors.Normalize(vmin=vmin, vmax=vmax)  # not representable on this range
    # A ``FuncNorm`` transforms *values*, not positions, so the unit-interval stretch
    # is wrapped into the data range; the norm then reproduces ``normalize`` exactly,
    # including its clamping, which is what makes the colour bar truthful.
    span = float(vmax) - float(vmin)

    # The colour bar also calls the transforms directly on layout coordinates
    # below vmin. Continue linearly there so log and sqrt stay invertible.
    def to_stretched(value: ArrayLike) -> np.ndarray:
        unit = (np.asarray(value, dtype=float) - vmin) / span
        return np.where(unit < 0, unit, forward(np.maximum(unit, 0)))

    def from_stretched(position: ArrayLike) -> np.ndarray:
        unit = np.asarray(position, dtype=float)
        return vmin + np.where(unit < 0, unit, inverse(np.maximum(unit, 0))) * span

    return mcolors.FuncNorm(functions=(to_stretched, from_stretched), vmin=vmin, vmax=vmax, clip=True)


def get_cmap(cmap: Colormap | str | None = None) -> Colormap:
    """Resolve *cmap* to a colour map object.

    Parameters
    ----------
    cmap : Colormap | str | None, optional
        Matplotlib colormap or registered name.

    Returns
    -------
    Colormap
        Matplotlib colour table for normalized intensities.

    Raises
    ------
    ValueError
        If a name is not registered with matplotlib.
    ImportError
        If a yt map is requested without the image extra.

    See Also
    --------
    cmap_info : Read physical usage suggestions and attribution.

    Notes
    -----
    ``None`` yields the default :data:`sauron_cmap`; a string is looked up in
    the matplotlib registry. A colour map is returned unchanged.
    Requesting a missing ``cmyt.*`` name loads yt's optional map provider.

    A palette only maps normalized values to channel intensities. Supply symmetric
    data limits separately for a velocity plot centred on zero.

    Examples
    --------
    Resolve the default and check its midpoint colour.

    >>> from pynbodyext.plot.image.cmaps import get_cmap
    >>> c = get_cmap()
    >>> assert c.name == "sauron" and c(0.5)[1] > c(0.5)[0]
    """
    if cmap is None:
        return sauron_cmap
    if isinstance(cmap, Colormap):
        return cmap
    if cmap.startswith("cmyt.") and cmap not in matplotlib.colormaps:
        try:
            import cmyt  # noqa: F401 - registers its own maps with Matplotlib
        except ModuleNotFoundError as exc:
            if exc.name != "cmyt":
                raise
            raise ImportError(f"Colour map {cmap!r} requires cmyt. Install pynbodyext-core[image].") from exc
    try:
        return matplotlib.colormaps[cmap]
    except KeyError as exc:
        raise ValueError(f"Unknown colour map {cmap!r}.") from exc


def _resolve_cmap(kwargs: dict[str, object]) -> None:
    """Load named maps on demand, leaving an omitted or None cmap to Matplotlib."""
    name = kwargs.get("cmap")
    if isinstance(name, str):
        kwargs["cmap"] = get_cmap(name)


def to_rgba(
    data: ArrayLike,
    cmap: Colormap | str | None = None,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    stretch: str = "linear",
    percentiles: tuple[float, float] | None = None,
    norm: Normalize | str | None = None,
    alpha: float | ArrayLike | None = None,
    bad: str | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Map a 2-D array of numbers to an ``(ny, nx, 4)`` RGBA image.

    Parameters
    ----------
    data : array_like
        2-D image.  Non-finite pixels come out transparent (or *bad*).
    cmap : str or Colormap, optional
        Colour map; defaults to :data:`sauron_cmap`.
    vmin, vmax, stretch, percentiles :
        Passed to :func:`~pynbodyext.imaging.image.smooth.normalize` to map the
        values onto ``[0, 1]``.
    norm : matplotlib.colors.Normalize, optional
        A ready-made norm, used instead of ``vmin``/``vmax``/``stretch``.
    alpha : float or array_like, optional
        Constant opacity, or a per-pixel array with the shape of *data*.
    bad : color, optional
        Colour for non-finite pixels; the default is fully transparent.

    Returns
    -------
    numpy.ndarray
        Float RGBA array with the shape ``(*data.shape, 4)``.

    See Also
    --------
    norm_from_stretch : Build a matching key for an invertible display scale.

    Notes
    -----
    Input order is [y, x]. Normalization and clipping can map distinct physical
    samples onto the same colour. Preserve the original measurement for numerical
    analysis.

    Examples
    --------
    Convert one row of four linear intensities to display channels.

    >>> from pynbodyext.plot.image.cmaps import to_rgba
    >>> import numpy as np
    >>> rgba = to_rgba(np.linspace(0, 1, 4).reshape(1, 4))
    >>> assert rgba.shape == (1, 4, 4) and np.allclose(rgba[..., 3], 1)
    """
    array = np.ma.asarray(data, dtype=float).filled(np.nan)
    if array.ndim != 2:
        raise ValueError(f"data must be a 2-D image, got shape {array.shape}.")
    colors = get_cmap(cmap)
    if norm is not None:
        valid = np.isfinite(array)
        if is_log_norm(norm):
            valid &= array > 0
        mapped = as_norm(norm)(np.ma.array(array, mask=~valid))
        values = np.ma.masked_invalid(np.ma.array(mapped, mask=~valid))
    else:
        values = normalize(array, vmin=vmin, vmax=vmax, stretch=stretch, percentiles=percentiles)
    if bad is not None:
        colors = colors.with_extremes(bad=cast("ColorType", bad))
    rgba = np.asarray(colors(values), dtype=float)
    if alpha is not None:
        alpha_array = np.asarray(alpha, dtype=float)
        if alpha_array.ndim and alpha_array.shape != array.shape:
            raise ValueError(f"alpha must be a scalar or have shape {array.shape}, got {alpha_array.shape}.")
        valid = ~np.ma.getmaskarray(values) & np.isfinite(np.asarray(values))
        np.copyto(rgba[..., 3], alpha_array, where=valid)
    return rgba


def _sauron_cdict(reverse: bool = False) -> dict[str, np.ndarray]:
    """Segment data of the SAURON map, built the way ``plotbin`` builds it.

    Mirroring that construction (rather than re-deriving the colours) is what keeps
    the two look-up tables identical; ``reverse`` flips the colour columns, which is
    exactly how ``plotbin`` defines ``sauron_r``.
    """
    red, green, blue = (SAURON_RGB[:, channel][::-1] if reverse else SAURON_RGB[:, channel] for channel in range(3))
    return {
        "red": np.column_stack([SAURON_POSITIONS, red, red]),
        "green": np.column_stack([SAURON_POSITIONS, green, green]),
        "blue": np.column_stack([SAURON_POSITIONS, blue, blue]),
    }


def _segmented(name: str, cdict: dict[str, np.ndarray]) -> LinearSegmentedColormap:
    """A ``LinearSegmentedColormap`` from per-channel ``(x, y0, y1)`` arrays.

    matplotlib converts the arrays itself; its stubs only ask for sequences of
    tuples keyed by channel name, hence the cast.
    """
    channels = cast("dict[Literal['red', 'green', 'blue', 'alpha'], Sequence[tuple[float, ...]]]", cdict)
    return LinearSegmentedColormap(name, channels)


#: The SAURON colormap, registered so that ``cmap="sauron"`` works.
sauron_cmap: LinearSegmentedColormap = _segmented("sauron", _sauron_cdict())

#: Reversed SAURON colormap (light grey → red → … → black), registered as ``"sauron_r"``.
sauron_cmap_r: LinearSegmentedColormap = _segmented("sauron_r", _sauron_cdict(reverse=True))

#: Alias of :data:`sauron_cmap` under the name it usually goes by in plotting code.
vel_cmap: LinearSegmentedColormap = sauron_cmap

#: Alias of :data:`sauron_cmap_r`.
vel_cmap_r: LinearSegmentedColormap = sauron_cmap_r

register_cmap(sauron_cmap)
register_cmap(sauron_cmap_r)


def _register_arepo_cubehelix() -> None:
    """Sample Green (2011, arXiv:1108.5083) using the two ArepoVTK table headers."""
    # start=2, rotations=1.5, hue=1, gamma=0.75. Phase uses the uncorrected fraction.
    x = np.linspace(0.0, 1.0, 256)
    intensity = x**0.75
    phase = 2 * np.pi * (2 / 3 + 1.5 * x)
    amplitude = intensity * (1.0 - intensity) / 2
    c, s = amplitude * np.cos(phase), amplitude * np.sin(phase)
    rgb = np.column_stack(
        (intensity - 0.14861 * c + 1.78277 * s, intensity - 0.29227 * c - 0.90649 * s, intensity + 1.97294 * c)
    )
    # ArepoVTK stores 8-bit channels. The shorter table drops the first 50 samples.
    table = np.rint(np.clip(rgb, 0, 1) * 255) / 255
    table.flags.writeable = False
    for name, start in (("arepo_cubehelix", 0), ("arepo_cubehelix_50", 50)):
        # ListedColormap.reversed() would share a mutable list between registry copies.
        register_cmap(mcolors.ListedColormap(table[start:], name=name))
        register_cmap(mcolors.ListedColormap(table[start:][::-1], name=name + "_r"))


_register_arepo_cubehelix()
