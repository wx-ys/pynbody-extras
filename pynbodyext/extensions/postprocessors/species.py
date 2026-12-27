"""Explicit composition and net energy source conventions for gas particles."""

from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.extensions._shared.species import _check_name, provides

__all__ = ["GasSpeciesField"]


@PostprocessorBase.dataclass
class GasSpeciesField(PostprocessorBase[SimArray | np.ndarray]):
    """Select one physical quantity from a gas composition or equilibrium result.

    Parameters
    ----------
    name : str
        Requested output key, e.g. nH or ne.
    source : GasSpecies, IonizationEquilibrium or HydrogenPartition, keyword-only
        Calculator configured to provide that output.

    Returns
    -------
    SimArray or ndarray
        ``.run(sim).value`` returns one value per gas element in the unit of the
        chosen species or cooling output. The valid and eos_replaced masks
        are boolean arrays.

    See Also
    --------
    GasSpecies : Specify the upstream chemical model.

    Notes
    -----
    Index the upstream mapping without changing units or row order.
    The source must provide the requested key. For consumers such as
    CGMProfile, apply any selection to the consumer or enclosing Pipeline
    so density and temperature rows stay aligned.

    Examples
    --------
    For gas of positive physical density, obtain hydrogen nuclei per cubic centimetre.

    >>> from pynbodyext.properties import GasSpeciesField
    >>> import numpy as np
    >>> from pynbodyext.properties import GasSpecies
    >>> number = GasSpeciesField("nH", source=GasSpecies(0.7))(gas)
    >>> assert np.all(number.in_units("cm^-3") > 0)
    """

    signature_name = "pynbodyext.properties.GasSpeciesField"

    name: str

    def __post_init__(self) -> None:
        _check_name(self.name)
        if not provides(self.source, self.name):
            raise ValueError(f"The gas model does not provide {self.name!r}.")

    def process(self, value: Any) -> SimArray | np.ndarray:
        """Extract the named physical field from a gas species measurement."""
        return value[self.name]
