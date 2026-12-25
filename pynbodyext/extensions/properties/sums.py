"""Sum particle values in the active selection."""

from typing import Any

from pynbodyext.calculate.nodes.properties import PropertyBase

__all__ = ["ParamSum"]


@PropertyBase.dataclass
class ParamSum(PropertyBase[Any]):
    """Sum a field across the current particle selection.

    Parameters
    ----------
    parameter : str
        Field name to sum.

    Returns
    -------
    scalar
        ``.run(sim).value`` returns the scalar total in the input field units.

    See Also
    --------
    ParamContain : Find a cumulative fraction instead.

    Notes
    -----
    Apply the array sum over all axes. A vector field also loses its component
    axis. A sum over an empty selection gives zero after the lifecycle warning.

    Examples
    --------
    Let stars contain four particles of ten million solar masses each.

    >>> from pynbodyext.properties import ParamSum
    >>> mass = ParamSum("mass")(stars)
    >>> assert float(mass.in_units("Msol")) == 4e7
    """

    signature_name = "pynbodyext.properties.ParamSum"

    parameter: str

    def calculate(self, sim: Any, params: Any = None) -> Any:
        """Sum all entries of the requested field over the active particle view."""
        return sim[params.parameter].sum()
