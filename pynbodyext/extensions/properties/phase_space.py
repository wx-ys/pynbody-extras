"""Measure six-dimensional mass density on the current particle selection."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.analysis.phase_space import PhaseSpaceEstimate, phase_space_density
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.kernels._phase_space import settings

__all__ = ["PhaseSpaceDensity"]


@PropertyBase.dataclass
class PhaseSpaceDensity(PropertyBase[PhaseSpaceEstimate]):
    """Estimate each selected particle's coarse-grained six-dimensional mass density.

    Read pos, vel and mass with physical units for one collisionless population.
    Unwrap periodic positions first. The current position and velocity frame
    is used unchanged.

    Parameters
    ----------
    k : int, default 32
        Rank of the other particle defining the support boundary, at least two.
    metric : str or pair, default "adaptive"
        Local regularized covariance, "block" for separate local isotropic
        scales, "global" for global RMS scales or fixed (kpc, km/s) scales.
    kernel : {"epanechnikov", "tophat"}, default "epanechnikov"
        Compact quadratic or uniform weight inside the support.
    leaf_size : int, default 256
        Target upper bound on particles per entropy cell, at least 16.
    batch_size : int, default 4096
        Positive upper bound on simultaneous queries.
    workers : int, default 1
        Positive number of requested search workers.

    Returns
    -------
    PhaseSpaceEstimate
        calc(sim) and calc.run(sim).value provide f in Msol kpc⁻³ (km/s)⁻³,
        support volume and effective count in selection order. Unresolved
        samples have NaN density.

    See Also
    --------
    PhaseSpaceDistribution : Reduce the same estimate on a threshold grid.
    phase_space_density : Work on arrays or query independent probes.

    Notes
    -----
    Use a binary entropy partition to choose local scales and search
    across partitions for neighbours. Divide the sum of mass times kernel
    weight by the six-dimensional ellipsoid volume. Exclude the source
    particle and the boundary from the sum. Check sensitivity to k and
    the metric before interpreting high densities.

    Examples
    --------
    For a stellar selection called stars with at least 33 distinct phase points,

    >>> from pynbodyext.properties import PhaseSpaceDensity
    >>> result = PhaseSpaceDensity(k=32)(stars)
    >>> assert result.f.shape == (len(stars),)
    """

    signature_name = "pynbodyext.properties.PhaseSpaceDensity"

    k: int = 32
    metric: str | tuple[Any, Any] = Param.static(default="adaptive", kw_only=True)
    kernel: str = Param.static(default="epanechnikov", kw_only=True)
    leaf_size: int = Param.static(default=256, kw_only=True)
    batch_size: int = Param.static(default=4096, kw_only=True)
    workers: int = Param.static(default=1, kw_only=True)

    def __post_init__(self) -> None:
        config = settings(self.k, self.metric, self.kernel, self.leaf_size, self.batch_size, self.workers)
        names = ("k", "metric", "kernel", "leaf_size", "batch_size", "workers")
        for name, value in zip(names, config, strict=True):
            setattr(self, name, value)
            record_init_value(self, name, value)

    def calculate(self, sim: SimSnap, params: Any = None) -> PhaseSpaceEstimate:
        """Estimate the density using only the selected particles as neighbours."""
        return phase_space_density(
            sim,
            k=self.k,
            metric=self.metric,
            kernel=self.kernel,
            leaf_size=self.leaf_size,
            batch_size=self.batch_size,
            workers=self.workers,
        )
