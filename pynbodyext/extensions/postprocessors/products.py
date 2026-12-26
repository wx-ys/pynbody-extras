"""Estimate an isotropic spatial power spectrum from a measured grid."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - generated source annotation
from pynbodyext.extensions.postprocessors._spectra import _k_axis
from pynbodyext.kernels.values import _reject_masked, _unit
from pynbodyext.products._layout import _XYZ, _blocks, _chunk_size, _layout, _size, _validate

__all__ = ["PowerSpectrum", "power_spectrum"]


def power_spectrum(
    result: Mapping[str, Any], k_edges: Any = None, *, field: str | None = None, subtract_mean: bool = True
) -> dict[str, Any]:
    """Isotropic auto spectrum of a finite scalar array on a uniform spatial grid.

    Parameters
    ----------
    result : mapping
        Finite scalar values with uniform spatial edges and axis names in bin order.
    k_edges : array-like, optional
        Increasing shell boundaries in inverse kpc. Omit for automatic bins.
    field : str, optional
        Name of the scalar array to transform.
    subtract_mean : bool
        Remove the grid mean before transforming, default True.

    Returns
    -------
    dict
        Per-shell count, mean k, power and variance contribution, plus k_edges. Power units are
        field units squared times kpc to the grid dimension.

    See Also
    --------
    read_product : Retrieve a complete uniform field before transforming.

    Notes
    -----
    The FFT assumes periodic boundaries. Treating a cutout as periodic can mix modes across
    artificial edges.

    Use the periodic Fourier convention k=2 pi n/L in inverse kpc. Shell
    means use P(k)=V |FFT(f)/N|², with V the length, area or volume.
    The optional k_edges also use inverse kpc and include the last right
    edge. Output counts include both signs of conjugate modes, DC and
    any Nyquist planes. Empty shells have zero variance and undefined
    power and mean k. Over all modes, summed variance recovers the field
    variance, or the mean square if subtract_mean=False. The global FFT
    needs its input and a half-complex transform in memory.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import power_spectrum
    >>> grid = {"axes": ("x",), "edges": ([0, 1, 2, 3, 4],), "values": np.array([1.0, 3.0, 1.0, 3.0])}
    >>> spectrum = power_spectrum(grid)
    >>> assert spectrum["count"].sum() == 4
    >>> assert np.isclose(spectrum["variance"].sum(), 1)
    """
    if not isinstance(subtract_mean, bool):
        raise ValueError("subtract_mean must be boolean.")
    _reject_masked(k_edges)
    grid = _layout(result, field)
    if not all(label in _XYZ for label in grid.axes):
        raise ValueError("Power spectra require spatial axes only.")
    steps = grid.regular_steps()
    source = result[grid.field]
    data = _validate(source, grid.shape).astype(float, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Power spectra require finite data.")
    if subtract_mean:
        # A large DC offset can hide a representable difference from the mean.
        data = data - data.flat[0]
        data -= data.mean()
    fft = np.fft.rfftn(data, norm="forward")
    freq = [2 * np.pi * np.fft.fftfreq(n, d=step) for n, step in zip(grid.shape, steps, strict=True)]
    freq[-1] = 2 * np.pi * np.fft.rfftfreq(grid.shape[-1], d=steps[-1])
    bins = _k_axis(k_edges, freq)
    # A real transform stores just one of the conjugates away from DC
    # and the Nyquist plane. Count full-complex modes exactly once.
    multiplicity = np.full(fft.shape[-1], 2, dtype=np.int64)
    multiplicity[0] = 1
    if grid.shape[-1] % 2 == 0:
        multiplicity[-1] = 1
    count = np.zeros(bins.nbins, dtype=np.int64)
    variance = np.zeros(bins.nbins)
    sum_k = np.zeros(bins.nbins)
    region = tuple(slice(0, n) for n in fft.shape)
    for block in _blocks(region, _chunk_size(None, fft.shape)):
        axes = np.ix_(*(k[s] for k, s in zip(freq, block, strict=True)))
        radial = np.sqrt(sum(k**2 for k in axes)).ravel()
        group, inside = bins.assign(radial)
        idx = group[inside]
        weight = np.broadcast_to(multiplicity[block[-1]], _size(block)).ravel()[inside]
        count += np.bincount(idx, weights=weight, minlength=bins.nbins).astype(np.int64)
        sum_k += np.bincount(idx, weights=weight * radial[inside], minlength=bins.nbins)
        variance += np.bincount(idx, weights=weight * np.abs(fft[block].ravel()[inside]) ** 2, minlength=bins.nbins)
    volume = np.prod(steps) * data.size
    mean_k = np.divide(sum_k, count, out=np.full_like(sum_k, np.nan), where=count > 0)
    power = np.divide(variance * volume, count, out=np.full_like(variance, np.nan), where=count > 0)
    squared = _unit(source) ** 2
    return {
        "k_edges": SimArray(bins.edges, "kpc^-1"),
        "k": SimArray(mean_k, "kpc^-1"),
        "count": count,
        "power": SimArray(power, squared * units.kpc**data.ndim),
        "variance": SimArray(variance, squared),
    }


@PostprocessorBase.dataclass
class PowerSpectrum(PostprocessorBase[dict[str, Any]]):
    """Apply power_spectrum to a gridded source within a calculator graph.

    Parameters
    ----------
    k_edges : array-like, optional
        Shell boundaries in angular wave number.
    field : str, optional
        Scalar grid component.
    subtract_mean : bool, optional
        Remove the uniform mode before transforming.
    source : calculator
        Produces a regular grid.

    Returns
    -------
    dict
        Spectral densities and shell contributions to the mean square.

    See Also
    --------
    power_spectrum : Analyze a detached grid.

    Notes
    -----
    Fourier modes assume periodic boundaries. Finite map windows redistribute power between
    shells.

    Examples
    --------
    Use a snapshot gas with two particles at x = 0 and 1000 pc.
    Three equal bins have counts 1, 1, 0 and population variance 2/9.

    >>> import numpy as np
    >>> from pynbodyext.properties import ChunkedProfile, PowerSpectrum
    >>> grid = ChunkedProfile({"x": [-500, 500, 1500, 2500]})
    >>> spectrum = PowerSpectrum(source=grid, field="count")(gas)
    >>> assert np.isclose(spectrum["variance"].sum(), 2 / 9)
    """

    signature_name = "pynbodyext.properties.PowerSpectrum"

    k_edges: Any = None
    field: str | None = None
    subtract_mean: bool = True

    def __post_init__(self) -> None:
        _reject_masked(self.k_edges)
        freeze_axis(self, "k_edges")

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Measure shell-averaged Fourier power for the selected grid field with optional mean subtraction."""
        return power_spectrum(value, self.k_edges, field=self.field, subtract_mean=self.subtract_mean)
