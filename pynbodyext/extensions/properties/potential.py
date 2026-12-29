"""Fit a detached potential on the current particle selection and reference frame."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.analysis.potential import PotentialModel, fit_cylindrical_potential, fit_potential
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.kernels import _cylindrical
from pynbodyext.kernels._scf import orders

__all__ = ["PotentialExpansion", "CylindricalExpansion"]


@PropertyBase.dataclass
class PotentialExpansion(PropertyBase[PotentialModel]):
    """Project a centred particle selection onto spherical potential basis functions.

    Parameters
    ----------
    scale_radius : length or calculator, optional
        Positive kpc scale. By default match the selected half-mass radius.
    basis : {"hernquist", "plummer"}, default "hernquist"
        Use a central density cusp or a finite-density core.
    nmax : int, default 8
        Maximum radial order, inclusive, from 0 to 64.
    lmax : int, default 4
        Maximum spherical harmonic degree, inclusive, from 0 to 16.
    symmetry : {"none", "axisymmetric", "triaxial"}, default "none"
        Keep all modes, only m=0, or only modes even in each coordinate.

    Returns
    -------
    PotentialModel
        Both calc(sim) and calc.run(sim).value yield a reusable model in physical
        kpc, Msol and km/s without references to the snapshot.

    See Also
    --------
    fit_potential : Fit arrays or a snapshot directly.
    OrbitIntegration : Integrate initial conditions in the measured field.

    Notes
    -----
    Supply pos and mass with units in a centred, unwrapped frame. The expansion
    uses every selected particle and requires positive total mass. High orders
    can resolve particle noise.

    Examples
    --------
    For a centred snapshot named sim with nonzero total mass, retain the monopole.

    >>> from pynbodyext.properties import PotentialExpansion
    >>> field = PotentialExpansion(scale_radius=2, nmax=0, lmax=0)(sim)
    >>> assert field.acceleration([3, 0, 0])[0] < 0
    """

    signature_name = "pynbodyext.properties.PotentialExpansion"

    scale_radius: Param[Any] = Param(default=None)
    basis: str = Param.static(default="hernquist", kw_only=True)
    nmax: int = Param.static(default=8, kw_only=True)
    lmax: int = Param.static(default=4, kw_only=True)
    symmetry: str = Param.static(default="none", kw_only=True)

    def __post_init__(self) -> None:
        orders(self.nmax, self.lmax, self.symmetry, self.basis)

    def calculate(self, sim: SimSnap, params: Any = None) -> PotentialModel:
        """Fit the selected snapshot, retaining only the coefficient model."""
        return fit_potential(
            sim,
            scale_radius=params.scale_radius,
            nmax=self.nmax,
            lmax=self.lmax,
            symmetry=self.symmetry,
            basis=self.basis,
        )


@PropertyBase.dataclass
class CylindricalExpansion(PropertyBase[PotentialModel]):
    """Measure a disk potential on a cylindrical grid in the current selection.

    Parameters
    ----------
    radii, heights : array-like
        Increasing physical knots in kpc, at least four per axis. Start the
        radial grid at zero and span both sides of the midplane in height.
    softening : length
        Positive length in kpc. For the cubic spline use the full support radius.
    kernel : {"plummer", "spline"}, default "plummer"
        Particle softening law for gravity sampling.
    mmax : int, default 4
        Highest retained azimuthal order, at most 32.
    nphi : int, default 32
        Uniform angles per ring, strictly greater than twice mmax.
    method : {"direct", "tree", "fmm"}, optional
        Isolated particle sampler. By default use direct at zero opening
        angle and tree at positive angles.
    theta : float, optional
        Opening angle. Defaults to 0.5 for an explicit tree or fmm and
        zero otherwise. Zero opens all cells.
    multipole_order : int, default 3
        Derivative order for the tree (0–5) or FMM (2–5).
    threads : int, default 0
        Number of workers for gravity sampling. Zero uses available workers.

    Returns
    -------
    PotentialModel
        Both calc(sim) and calc.run(sim).value return a detached field in
        kpc and km/s. Targets must remain inside the fitted grid.

    See Also
    --------
    PotentialExpansion : Fit a spherical basis to a separate mass component.
    fit_cylindrical_potential : Fit a disk directly on arrays or a snapshot.

    Notes
    -----
    Supply a centred disk in the xy plane. Fitting requires native gravity.
    The stored field contains azimuthal coefficients and physical grid knots.

    Examples
    --------
    Use a centred disk snapshot named sim.

    >>> from pynbodyext.properties import CylindricalExpansion
    >>> calc = CylindricalExpansion([0, 1, 2, 3], [-2, -1, 0, 1, 2], 0.5)
    >>> assert calc(sim).acceleration([2, 0, 0]).shape == (3,)
    """

    signature_name = "pynbodyext.properties.CylindricalExpansion"
    signature_version = 1

    radii: Any
    heights: Any
    softening: Any
    kernel: str = Param.static(default="plummer", kw_only=True)
    mmax: int = Param.static(default=4, kw_only=True)
    nphi: int = Param.static(default=32, kw_only=True)
    method: str | None = Param.static(default=None, kw_only=True)
    theta: float | None = Param.static(default=None, kw_only=True)
    multipole_order: int = Param.static(default=3, kw_only=True)
    threads: int = Param.static(default=0, kw_only=True)

    def __post_init__(self) -> None:
        _cylindrical.check_kernel(self.kernel)
        method, theta, order = _cylindrical.sampling(self.method, self.theta, self.multipole_order)
        r, z, *config = _cylindrical.settings(
            self.radii, self.heights, self.softening, self.mmax, self.nphi, theta, self.threads
        )
        names = ("radii", "heights", "softening", "mmax", "nphi", "theta", "threads", "method", "multipole_order")
        for name, value in zip(names, (tuple(r.tolist()), tuple(z.tolist()), *config, method, order), strict=True):
            setattr(self, name, value)
            record_init_value(self, name, value)

    def calculate(self, sim: SimSnap, params: Any = None) -> PotentialModel:
        """Sample the selected softened field and retain its harmonic grid."""
        return fit_cylindrical_potential(
            sim,
            radii=self.radii,
            heights=self.heights,
            softening=self.softening,
            kernel=self.kernel,
            mmax=self.mmax,
            nphi=self.nphi,
            theta=self.theta,
            method=self.method,
            multipole_order=self.multipole_order,
            threads=self.threads,
        )
