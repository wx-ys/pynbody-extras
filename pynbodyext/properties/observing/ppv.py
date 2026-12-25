"""Historical imports and HDF5 export for velocity-resolved projections."""

from collections.abc import Mapping
from os import PathLike
from typing import Any

import numpy as np

from pynbodyext.extensions.posts.ppv import PositionVelocity, PPVSpectrum, position_velocity, ppv_spectrum
from pynbodyext.extensions.properties.ppv import PPVCube
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

__all__ = ["PPVSpectrum", "PositionVelocity", "PPVCube", "position_velocity", "ppv_spectrum", "write_ppv"]


def write_ppv(result: Mapping[str, Any], path: str | PathLike[str]) -> None:
    """Write a PPV cube with physical edges and units to a new HDF5 file.

    Parameters
    ----------
    result : mapping
        Measured PPVCube containing channel weights and coordinate edges.
    path : path-like
        New local HDF5 destination. An existing path raises FileExistsError.

    Returns
    -------
    None
        The datasets and attributes are written to disk.

    See Also
    --------
    ppv_spectrum : Collapse channels over the aperture before export.

    Notes
    -----
    Store channel integrals in spatial bin order with velocity last. The export
    preserves the original cube weights without converting to density per unit
    velocity.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc. Use an
    empty temporary directory tmp_path.

    >>> import numpy as np
    >>> from pynbodyext.properties import write_ppv, PPVCube
    >>> import h5py
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> path = tmp_path / "example-ppv.h5"
    >>> write_ppv(cube, path)
    >>> with h5py.File(path) as f:
    ...     np.testing.assert_array_equal(f["velocity_edges"], [-20, 0, 20])
    ...     np.testing.assert_array_equal(f["cube"], cube["cube"])
    """
    import h5py

    with h5py.File(path, "x") as file:
        for key, value in result.items():
            if isinstance(value, str):
                file.attrs[key] = value
            else:
                dataset = file.create_dataset(key, data=np.asarray(value))
                dataset.attrs["units"] = str(value.units)


_legacy_names(__name__)
