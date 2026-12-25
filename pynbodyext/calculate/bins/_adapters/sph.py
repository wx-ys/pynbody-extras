"""Expose SPH views on grids without importing renderers for ordinary counts."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.result import BinNDResult
    from pynbodyext.calculate.bins.sph_render import SphRender
else:
    from typing import ForwardRef

    def _render_type() -> type[SphRender]:
        from pynbodyext.calculate.bins.sph_render import SphRender

        return SphRender

    SphRender = ForwardRef("_render_type()")


# The settings cache owns only factory views. Track every live view separately,
# without retaining grids, temporary renders or weak references in pickles.
_LIVE_RENDERS: weakref.WeakKeyDictionary[BinSphRenderMixin, weakref.WeakSet[SphRender]] = weakref.WeakKeyDictionary()


class BinSphRenderMixin:
    """Provides the :attr:`sph_render` view for :class:`~pynbodyext.calculate.bins.result.BinNDResult`.

    See Also
    --------
    BinNDResult : Inspect measured columns and grid geometry.

    Notes
    -----
    Access `result.sph_render` on the binned result to request a smoothed
    field. Check particle smoothing lengths, kernel and boundary treatment
    before comparing the map with a direct bin sum.

    Examples
    --------
    Supply smoothing lengths in the position units before evaluating the map.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> sim["smooth"] = SimArray([0.4, 0.4, 0.4], "kpc")
    >>> plane = (x @ Bin1D("y", -1.5, 1.5, 3))(sim)
    >>> rendered = plane.sph_render["mass.sum"]
    >>> assert rendered.shape == (3, 3)
    >>> assert np.nansum(rendered.in_units("Msol")) > 0
    """

    def _track_render(self, view: SphRender) -> None:
        _LIVE_RENDERS.setdefault(self, weakref.WeakSet()).add(view)

    def _invalidate_sph(self) -> None:
        for view in _LIVE_RENDERS.get(self, ()):
            view.invalidate()

    def _measured_renders(self):
        for (kernel, floor, wrap, smooth, sampling, *_), view in self.__dict__.get("_sph_render_views", {}).items():
            if view._renders:
                label = kernel if isinstance(kernel, (str, type(None))) else type(kernel).__name__
                yield (
                    f"sph(kernel={label},floor={floor},wrap={wrap},smooth={smooth},sampling={sampling})",
                    view._renders,
                )

    @property
    def sph_render(self) -> SphRender:
        """Kernel-smoothed queries over this result: ``bins.sph_render["mass.sum"]``.

        The same queries as ``bins[...]``, with particles smeared by their SPH
        kernel instead of counted in their cell: cells borrow from their
        neighbours, so a noisy map comes out smooth and a sparse one keeps its
        neighbours' signal.  ``bins.s.sph_render[...]`` does it for one family or
        sub-result.

        By default all statistics use the same kernel support at the cell
        centres. To compare count, sum, mean and RMS to upstream pixel
        assignment, use ``bins.sph_render(sampling="pynbody")``. The
        result's derived properties join in too: ``"mass.sum.density"``, and any
        property registered ``allow_sph=True`` such as ``"gas_fraction"``, which
        is then the ratio of the kernel-integrated masses.

        Notes
        -----
        A render answers "how much of this query lands in the cell", so the units
        are the strict query's own: ``count`` is a kernel-integrated *number of
        particles* — fractional by nature — and ``mass.sum`` is a mass.
        :class:`pynbody.sph.renderers.ImageRenderer` answers a different question,
        "what is the value of the field here" (it accumulates
        ``Σ_i q_i W_i m_i/ρ_i``), which is what to reach for when you want a
        temperature or density map rather than a cell census; the two differ by
        the cell's measure for the same sampling. The module docstring works the
        relation out and shows how to reproduce pynbody's volume-weighted mean::

            sim["vol"] = sim["mass"] / sim["rho"]  # the volume a particle takes
            bins.sph_render(sampling="pynbody")["vz.mean@vol"]

        Returns
        -------
        SphRender
            A view; index it with a query such as ``"mass.sum"``, ``"count"`` or
            ``"vz.median"``, ``"vz.mean@mass"``, or a derived key such as
            ``"mass.sum.density"``.  See :class:`SphRender` for what each part
            means and which results can be rendered.  The view is callable to
            change its settings — ``bins.sph_render(smooth="kdtree")`` — which is
            how a *mixed* particle set gets rendered.

        Raises
        ------
        ValueError
            If the result is not two or three spatial axes with evenly spaced
            bins, or the snapshot has no smoothing lengths.  Raised on the first
            query, not on this property.

        Examples
        --------
        >>> bins.sph_render["count"]  # doctest: +SKIP
        >>> bins.sph_render["vz.median"]  # doctest: +SKIP
        >>> bins.sph_render["mass.sum.density"]  # doctest: +SKIP
        >>> bins.sph_render(smooth="kdtree")["gas_fraction"]  # doctest: +SKIP
        >>> bins.sph_render["vz.mean@vol"]  # doctest: +SKIP
        >>> bins.s.sph_render["vz.mean"]  # doctest: +SKIP
        """
        from pynbodyext.calculate.bins.sph_render import _sph_render_view

        return _sph_render_view(cast("BinNDResult", self))
