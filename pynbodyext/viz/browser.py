"""Browse one tiled scientific map in detector coordinates."""

from pathlib import Path
from typing import Any

import numpy as np

from pynbodyext.plot.image.cmaps import _resolve_cmap

from .tiles import TileWindow, _header, read_tiles


class TileBrowser:
    """Refresh a bounded preview on pan and zoom, retaining the first usable color scale.

    Parameters
    ----------
    path : str | Path
        Path to the HDF5 detector file.
    field : str
        Name of the science image to preview.
    max_side : int, default 1024
        Upper bound on preview size along the longer side.
    ax : Axes, optional
        Existing Matplotlib axes. Omit to create axes.
    **style : keyword arguments
        Image display options, including fixed colour limits.

    Returns
    -------
    TileBrowser
        Matplotlib browser exposing its latest TileWindow.

    See Also
    --------
    read_tiles : Read exact values from the full detector at level zero.

    Notes
    -----
    Keep a reference to this object while using the figure. The selected
    file must remain unchanged until disconnect(). No file stays open.
    Explicit limits stay fixed. Empty or constant previews use provisional
    automatic limits until a window provides a range of valid samples.

    The preview subsamples the stored detector. Use the original level for
    quantitative pixel comparisons.

    Examples
    --------
    Use an immutable completed file path with a 3 by 2 column map.

    >>> from pynbodyext import viz
    >>> b = viz.TileBrowser(path, "column", max_side=2)
    >>> assert b.window.level == 1
    >>> b.disconnect()
    """

    window: TileWindow
    artist: Any = None

    def __init__(self, path: str | Path, field: str, *, max_side: int = 1024, ax: Any = None, **style: Any) -> None:
        import h5py
        from matplotlib.colors import LogNorm, Normalize

        if isinstance(max_side, (bool, np.timedelta64)) or not isinstance(max_side, (int, np.integer)) or max_side < 1:
            raise ValueError("max_side must be a positive integer.")
        self.path = Path(path).resolve()
        self.field = field
        self.max_side = int(max_side)
        with h5py.File(self.path, "r") as handle:
            request, _ = _header(handle)
        if field not in {name for name, *_ in request.projections}:
            raise ValueError("Choose an available map name.")
        _resolve_cmap(style)
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        self.ax = ax
        self._style = style
        norm = style.get("norm")
        self._low = getattr(norm, "vmin", style.get("vmin"))
        self._high = getattr(norm, "vmax", style.get("vmax"))
        # Custom norms own their scaling rules.
        standard = norm in (None, "linear", "log") or type(norm) in (Normalize, LogNorm)
        self._pending = standard and (self._low is None or self._high is None)
        self._edges = request.camera.edges
        x, y = self._edges
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_ylim(float(y[0]), float(y[-1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{request.camera.axes[0]} [{x.units}]")
        ax.set_ylabel(f"{request.camera.axes[1]} [{y.units}]")
        self._refresh(ax)
        self._ids = [ax.callbacks.connect(event, self._refresh) for event in ("xlim_changed", "ylim_changed")]
        self._scroll_id = ax.figure.canvas.mpl_connect("scroll_event", self._zoom)

    @staticmethod
    def _bounds(edges: np.ndarray, limits: tuple[float, float]) -> slice:
        lo, hi = sorted(limits)
        start = max(int(np.searchsorted(edges, lo, side="right")) - 1, 0)
        stop = min(int(np.searchsorted(edges, hi, side="left")), len(edges) - 1)
        return slice(start, stop)

    def _scale(self, artist: Any, data: np.ndarray) -> None:
        """Avoid freezing an automatic linear or logarithmic range on a blank preview."""
        from matplotlib.colors import LogNorm

        logarithmic = isinstance(artist.norm, LogNorm)
        valid = np.isfinite(data)
        if logarithmic:
            valid &= data > 0
        values = data[valid]
        low, high = self._low, self._high
        if values.size:
            if low is None:
                low = float(values.min())
            if high is None:
                high = float(values.max())
            if low < high:
                self._pending = False
                artist.set_clim(low, high)
                return
        # Keep a drawable range even for one positive log sample or one pinned bound.
        centre = self._low if self._low is not None else self._high
        if centre is None:
            centre = low if low is not None else (1.0 if logarithmic else 0.0)
        pad = abs(centre) * 0.1 or 0.1
        artist.set_clim(centre - pad if self._low is None else centre, centre + pad if self._high is None else centre)

    def _refresh(self, ax: Any) -> None:
        x = self._bounds(np.asarray(self._edges[0]), ax.get_xlim())
        y = self._bounds(np.asarray(self._edges[1]), ax.get_ylim())
        if x.stop <= x.start or y.stop <= y.start:
            return
        if self.artist is not None and self.window.region == (y, x):
            return
        size = max(x.stop - x.start, y.stop - y.start)
        level = ((size - 1) // self.max_side).bit_length()
        window = read_tiles(self.path, fields=[self.field], region=(y, x), level=level)
        image = window.image(self.field)
        style = self._style.copy()
        if self.artist is not None:
            style.pop("vmin", None)
            style.pop("vmax", None)
            style.update(norm=self.artist.norm, cmap=self.artist.cmap)
        new = ax.pcolormesh(image.x_edges, image.y_edges, image.data, **style)
        if self._pending:
            self._scale(new, image.data)
        if self.artist is not None:
            self.artist.remove()
        self.artist, self.window = new, window
        ax.figure.canvas.draw_idle()

    def _zoom(self, event: Any) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None or not event.step:
            return
        scale = 0.5 if event.step > 0 else 2.0
        x = event.xdata + (np.asarray(self.ax.get_xlim()) - event.xdata) * scale
        y = event.ydata + (np.asarray(self.ax.get_ylim()) - event.ydata) * scale
        self.ax.set_xlim(x, emit=False)
        self.ax.set_ylim(y)

    def disconnect(self) -> None:
        """Keep the current picture and stop all file reads from this browser."""
        for cid in self._ids:
            self.ax.callbacks.disconnect(cid)
        self.ax.figure.canvas.mpl_disconnect(self._scroll_id)
