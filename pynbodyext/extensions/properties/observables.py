"""Projected signals from the volumes of gas particles in a physical grid."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._gas_maps import project_gas, validate_projection
from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage, projection_image
from pynbodyext.calculate.bins.measurements import particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._axes import _same_frame

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
else:
    from typing import ForwardRef

    from pynbodyext.calculate.bins.images import image_type  # noqa: F401 - resolved by get_type_hints

    ImageData = ForwardRef("image_type()")

__all__ = ["GasProjection", "gas_projection_image"]


@PropertyBase.dataclass
class GasProjection(PropertyBase[dict[str, Any]]):
    """Project optically thin gas onto two physical Cartesian axes.

    Select gas with positive density, physical number densities and temperature.
    Choose the line of sight and subtract the systemic velocity before measuring
    the kinetic SZ signal.

    Parameters
    ----------
    bins : BinND
        Two continuous axes from x, y and z. The first runs horizontally.
        Supply edges, lows and highs in the position field's current units.
        Unit-bearing vmin and vmax may use any compatible length units.
        Apply gas selection and frame changes to this property or its
        enclosing Pipeline so the grid and velocities share the same frame.
    sz : bool, default True
        Compute Thomson depth, nonrelativistic thermal Compton y and
        kinetic fractional temperature shift. Set False for X-rays only.
    electron_field, temperature_field, hydrogen_field : str or GasSpeciesField
        Electron number density, electron temperature and hydrogen nucleus
        number density. Supply physical fields convertible to cm^-3, K
        and cm^-3, respectively. An equilibrium measurement can provide
        all three from the same kinetic state.
    xray_coefficient_field, emissivity_field : str, optional
        Request X-rays by supplying one field integrated over the chosen
        source-frame energy band. Give either a coefficient in erg cm^3/s
        multiplied by n_e n_H or volume emissivity in erg/s/cm^3 directly.

    Returns
    -------
    dict
        .run(sim).value contains the following measurements.
        Maps have shape (nx, ny) in bin order. The result includes count,
        pixel_area in kpc^2, x_edges and y_edges in kpc and the original
        x_axis, y_axis and los_axis coordinate names. SZ maps are
        dimensionless optical_depth, compton_y and ksz_delta_t_over_t.
        X-ray maps are xray_luminosity in erg/s and intrinsic
        xray_surface_brightness in erg/s/cm^2/sr.

    See Also
    --------
    gas_aperture : Integrate the stored signal over a physical aperture.

    Notes
    -----
    Each particle contributes its full volume V = mass/rho to the pixel
    containing its centre. Empty pixels have zero signal. For pixel area
    A the contribution to optical depth is d_tau = sigma_T n_e V / A.
    Sum d_tau times k_B T/(m_e c^2) for y and times -v_los/c for the
    kinetic signal. Positive velocity along the remaining coordinate is
    receding, independent of the order of the displayed axes.
    Isotropic emission gives L = sum(emissivity V) and brightness L/(4 pi A).
    No absorption, redshift dimming, spectral model or smoothing is applied.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GasProjection
    >>> maps = GasProjection(sky)(gas)
    >>> np.testing.assert_array_equal(np.sign(maps["ksz_delta_t_over_t"][:, 0]), [1, -1])
    """

    signature_name = "pynbodyext.properties.GasProjection"

    bins: Param[BinNDResult]
    sz: bool = Param.static(default=True, kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    xray_coefficient_field: str | None = Param.static(default=None, kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        check_gas_input(self.temperature_field, "temperature")
        _same_frame(self.bins, "GasProjection")
        validate_projection(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Project the selected gas onto Cartesian pixels to obtain the requested SZ or X-ray maps."""
        return project_gas(sim, params, particle_inputs(params.bins))

    def image(self, field: str) -> ImagePlan:
        """Select a physical map for subsequent image operations.

        Notes
        -----
        Choose optical_depth for electron column density times the Thomson
        cross section, compton_y for the thermal SZ signal or
        ksz_delta_t_over_t for the sum of -v_los / c weighted by optical
        depth. Positive receding velocities give negative kinematic signals.
        An emission field enables xray_luminosity and xray_surface_brightness.
        The plan returns rows along y and columns along x.

        Examples
        --------
        On a two-column, one-row grid, put approaching gas on the left and
        receding gas on the right. Supply mass, density, electron density,
        temperature and velocities, with z as the line of sight.

        >>> from pynbodyext.calculate import Bin1D
        >>> from pynbodyext.properties import GasProjection
        >>> sky = Bin1D("x", edges=[0.0, 1.0, 2.0]) @ Bin1D("y", edges=[0.0, 1.0])
        >>> im = GasProjection(sky).image("ksz_delta_t_over_t")(gas)
        >>> assert im.shape == (1, 2) and im.data[0, 0] > 0 > im.data[0, 1]
        """
        return ProjectionImage(field)(self)


def gas_projection_image(result: Mapping[str, Any], field: str) -> "ImageData":
    """Turn a live or stored GasProjection map into a physical image.

    Parameters
    ----------
    result : mapping
        Projected map with named fields and physical bin edges.
    field : str
        Name of the two-dimensional quantity to display.

    Returns
    -------
    ImageData
        Image with shape (ny, nx) retaining the selected field units.

    See Also
    --------
    GasProjection : Calculate the underlying gas maps.

    Notes
    -----
    The named field is transposed from bin order to image rows and columns.
    Both axes retain their physical edges in kpc, including nonuniform grids.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import gas_projection_image, GasProjection
    >>> maps = GasProjection(sky)(gas)
    >>> image = gas_projection_image(maps, "ksz_delta_t_over_t")
    >>> np.testing.assert_array_equal(np.sign(image.data), [[1, -1]])
    """
    return projection_image(result, field)
