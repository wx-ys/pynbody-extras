"""Physical measurements and auditable selections on existing clump hierarchies."""

from typing import Any

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.kernels.clump_catalogue import grid_clump_catalogue

__all__ = ["GridClumpCatalogue"]


@PostprocessorBase.dataclass
class GridClumpCatalogue(PostprocessorBase[dict[str, Any]]):
    """Measure and select connected grid regions in a calculation pipeline.

    Parameters
    ----------
    min_count : int, default 1
        Minimum membership count.
    min_mass : mass, default 0
        Minimum group mass in solar masses.
    leaves_only : bool, default False
        Retain only terminal groups in the selection.
    max_unresolved_mass_fraction : float, optional
        Upper bound on the mass fraction failing the Jeans resolution check.
    min_length_ratio : float, default 1
        Minimum Jeans length divided by the largest cell width.
    min_mass_ratio : float, default 1
        Minimum Jeans mass divided by the cell mass.
    source : Pipeline
        Aligned groups and grid, optionally velocity, temperature and sound_speed.

    Returns
    -------
    dict
        .run(sim).value contains group masses in Msol, centres in kpc, selected
        flags, selected_count and rejection reasons.

    See Also
    --------
    grid_clump_catalogue : Work with existing group and grid mappings.

    Notes
    -----
    Each cell contributes its volume times density to the group mass. Selection
    leaves rejected rows available for inspection. Jeans resolution requires sound
    speed. Groups at different levels can share mass.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridClumpCatalogue, ParticleDeposit, GridClumps
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> from pynbodyext.calculate import Pipeline
    >>> groups = GridClumps([0.5], source=src)
    >>> inputs = Pipeline({"groups": groups, "grid": src})
    >>> out = GridClumpCatalogue(source=inputs, min_mass=3)(gas)
    >>> np.testing.assert_allclose(out["mass"], [2])
    >>> assert out["selected_count"] == 0
    """

    signature_name = "pynbodyext.properties.GridClumpCatalogue"
    signature_version = 2
    min_count: int = 1
    min_mass: Any = 0.0
    leaves_only: bool = False
    max_unresolved_mass_fraction: float | None = None
    min_length_ratio: float = 1.0
    min_mass_ratio: float = 1.0

    def process(self, value: Any) -> dict[str, Any]:
        """Measure connected grid regions and flag those passing the size, mass and optional Jeans cuts."""
        return grid_clump_catalogue(
            **value,
            min_count=self.min_count,
            min_mass=self.min_mass,
            leaves_only=self.leaves_only,
            max_unresolved_mass_fraction=self.max_unresolved_mass_fraction,
            min_length_ratio=self.min_length_ratio,
            min_mass_ratio=self.min_mass_ratio,
        )
