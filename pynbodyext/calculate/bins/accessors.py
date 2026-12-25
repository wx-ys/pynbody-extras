"""Accessors for retrieving the particles of individual bins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .selectors import normalize_flat_bin_selector, normalize_nd_bin_selector

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


class BinParticlesAccessor:
    """Select particles by one or more cells of a live grid.

    Parameters
    ----------
    bins : BinNDResult
        Live result with particle membership in the current selection.

    Returns
    -------
    BinParticlesAccessor
        The particles_at_bin interface. Indexing returns a SimSnap subset.

    See Also
    --------
    SubBinNDResult : Retain the grid while selecting a subset of particles.

    Notes
    -----
    Use flat integer indices, slices, Boolean bin masks or a tuple of per-axis
    selectors in grid order. Flat indexing varies the last axis fastest. A Boolean
    mask here selects bins. Applying a particle mask directly to the result
    instead creates a subgrid.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinParticlesAccessor, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> grid = (x @ y)(sim)
    >>> cells = grid.particles_at_bin
    >>> assert isinstance(cells, BinParticlesAccessor)
    >>> np.testing.assert_allclose(cells[0]["mass"], [1, 3])
    >>> assert len(cells[1:]) == 1
    >>> assert len(cells[:, 0]) == 3
    """

    def __init__(self, bins: BinNDResult) -> None:
        self._bins = bins

    def __repr__(self) -> str:
        return f"<BinParticlesAccessor for {self._bins}>"

    def __getitem__(self, selector: Any) -> SimSnap:
        """Return the ``SimSnap`` subset for the selected bin(s).

        Parameters
        ----------
        selector : int, slice, bool mask, sequence of int, or N-D tuple
            Bin selector as used for NumPy indexing.

        Returns
        -------
        SimSnap
            The particle subset (sim sub-snapshot) for the selected bin(s).

        Raises
        ------
        TypeError
            If ``selector`` is a string or otherwise unsupported.
        IndexError
            If a bin index is out of range.
        """
        if isinstance(selector, str):
            raise TypeError("particles_at_bin does not accept string queries; use bins[...] for per-bin arrays.")
        if isinstance(selector, tuple):
            flat = normalize_nd_bin_selector(selector, self._bins.shape_bins)
        else:
            flat = normalize_flat_bin_selector(selector, self._bins.nbins)

        if flat.size == 0:
            return self._bins.sim[np.asarray([], dtype=int)]

        bin_data = self._bins.model.bin_data
        bin_indptr = self._bins.model.bin_indptr
        assert bin_data is not None and bin_indptr is not None
        groups = [bin_data[bin_indptr[int(i)] : bin_indptr[int(i) + 1]] for i in flat]
        indices = np.concatenate(groups) if groups else np.asarray([], dtype=int)
        if indices.size:
            indices = np.unique(indices)
        return self._bins.sim[np.sort(indices)]
