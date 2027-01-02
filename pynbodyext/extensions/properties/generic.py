"""Measure centres, angular momentum, rotational support, virial radius and pattern speed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from pynbody import units
from pynbody.analysis.cosmology import rho_crit
from pynbody.analysis.halo import hybrid_center, shrink_sphere_center, virial_radius
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.kernels.radial import overdensity_roots
from pynbodyext.util.arrays import finite_number

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap


__all__ = ["CenPos", "CenVel", "AngMomVec", "KappaRot", "KappaRotMean", "VirialRadius", "SpinParam", "PatternSpeed"]


@PropertyBase.dataclass
class CenPos(PropertyBase[SimArray | np.ndarray]):
    """Locate the centre of the current particle selection.

    Parameters
    ----------
    mode : {"ssc", "com", "pot", "hyb"}, default ssc
        Shrinking sphere, centre of mass, minimum potential or hybrid centre.

    Returns
    -------
    SimArray or ndarray
        ``.run(sim).value`` returns three coordinates in position units.

    See Also
    --------
    CenVel : Determine the velocity of the same selection.

    Notes
    -----
    Unwrap periodic positions first. The centre of mass is sum(m x)/sum(m)
    and requires a nonzero mass sum. Potential centring reads phi and
    selects the first minimum. The remaining modes call pynbody's shrinking
    sphere and hybrid routines. The hybrid search uses a 5 kpc aperture.

    Examples
    --------
    Let stars have opposite equal-mass pairs about the origin.

    >>> from pynbodyext.properties import CenPos
    >>> import numpy as np
    >>> centre = CenPos("com")(stars)
    >>> assert np.allclose(centre, 0)
    """

    signature_name = "pynbodyext.properties.CenPos"

    mode: Literal["ssc", "com", "pot", "hyb"] = "ssc"

    def __post_init__(self) -> None:
        if self.mode not in ("ssc", "com", "pot", "hyb"):
            raise ValueError(f"Invalid mode: {self.mode}. Expected one of ['ssc', 'com', 'pot', 'hyb'].")

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray | np.ndarray:
        """Locate the centre by mass, minimum potential, shrinking spheres or the hybrid estimator."""
        if params.mode == "com":
            cen = cast("SimArray", sim.mean_by_mass("pos"))
        elif params.mode == "pot":
            i = sim["phi"].argmin()
            cen = cast("SimArray", sim["pos"][i].copy())
        elif params.mode == "ssc":
            cen = cast("SimArray", shrink_sphere_center(sim))
        elif params.mode == "hyb":
            cen = cast("SimArray", hybrid_center(sim, r="5 kpc"))
        else:
            raise ValueError(f"Invalid mode: {params.mode}. Expected one of ['ssc', 'com', 'pot', 'hyb'].")
        if isinstance(cen, SimArray):
            cen.sim = sim
        return cen


@PropertyBase.dataclass
class CenVel(PropertyBase[SimArray]):
    """Measure the mass-weighted velocity of a particle selection.

    Parameters
    ----------
    mode : {"com"}, default com
        Use the mass-weighted mean of the selected velocities.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns three components in velocity units.

    See Also
    --------
    CenPos : Locate the spatial centre separately.

    Notes
    -----
    Compute sum(m v)/sum(m) on the current view, requiring nonzero total
    mass. To measure the velocity of a core, restrict the input first.
    The calculator leaves the original velocities unchanged.

    Examples
    --------
    For equal-mass star pairs with opposite velocities, check the bulk motion.

    >>> from pynbodyext.properties import CenVel
    >>> import numpy as np
    >>> bulk = CenVel()(stars)
    >>> assert np.allclose(bulk, 0)
    """

    signature_name = "pynbodyext.properties.CenVel"

    mode: Literal["com"] = "com"

    def __post_init__(self) -> None:
        if self.mode != "com":
            raise ValueError(f"Invalid mode: {self.mode}. Expected 'com'.")

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Return the mass-weighted mean velocity of the current particle view."""
        if params.mode == "com":
            cen = cast("SimArray", sim.mean_by_mass("vel"))
        else:
            raise ValueError(f"Invalid mode: {params.mode}. Expected one of ['com'].")
        if isinstance(cen, SimArray):
            cen.sim = sim
        return cen


@PropertyBase.dataclass
class AngMomVec(PropertyBase[SimArray]):
    """Sum particle angular momenta about the active origin.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns an xyz vector in mass times length times speed.

    See Also
    --------
    SpinProfile : Measure misalignment or counterrotation.

    Notes
    -----
    Compute sum(m r cross v) from mass, pos and vel. Centre and subtract
    bulk motion first. Empty selections, zero spin and nonfinite results
    raise ValueError because the orientation is undefined.

    Examples
    --------
    Use centred prograde stars in the xy plane, with rest-frame velocities.

    >>> from pynbodyext.properties import AngMomVec
    >>> spin = AngMomVec()(stars)
    >>> assert spin[2] > 0
    """

    signature_name = "pynbodyext.properties.AngMomVec"

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Sum the mass-weighted cross products of position and velocity about the active origin."""
        if len(sim) == 0:
            self.warning("AngMomVec received an empty particle snapshot")
            raise ValueError("Cannot compute angular momentum for an empty particle snapshot.")

        mass = sim["mass"].reshape((len(sim["mass"]), 1))
        pos = sim["pos"]
        vel = sim["vel"]

        cross = np.cross(pos, vel)
        angmom = (mass * cross).sum(axis=0)

        if not np.all(np.isfinite(angmom)):
            self.warning(f"AngMomVec produced a non-finite vector: {angmom}")
            raise ValueError(f"Angular momentum vector contains non-finite values: {angmom}.")
        if np.all(angmom == 0):
            self.warning("AngMomVec produced a zero vector")
            raise ValueError("Angular momentum vector is zero; cannot define an orientation.")

        angmom.units = sim["mass"].units * sim["pos"].units * sim["vel"].units
        return angmom


def _specific_energies(sim: SimSnap) -> tuple[np.ndarray, np.ndarray]:
    """Express both specific energies in the squared azimuthal velocity unit."""
    velocity, energy = sim["vcxy"], sim["ke"]
    scale = 1.0
    if units.has_unit(velocity) or units.has_unit(energy):
        if not (units.has_unit(velocity) and units.has_unit(energy)):
            raise ValueError("vcxy and ke must both carry compatible units or both be unlabelled.")
        scale = energy.units.ratio(velocity.units**2, **sim.conversion_context())
    return 0.5 * np.square(np.asarray(velocity, dtype=float)), np.asarray(energy, dtype=float) * scale


@PropertyBase.dataclass
class KappaRot(PropertyBase[float]):
    """Calculate the fraction of kinetic energy in ordered rotation.

    Returns
    -------
    float
        ``.run(sim).value`` returns a dimensionless fraction of the total kinetic
        energy.

    See Also
    --------
    KappaCo : Restrict the numerator to prograde motion.

    Notes
    -----
    For a centred, face-on sample with bulk motion removed, use
    sum(m vcxy²/2) / sum(m ke) [1]_. Here ke is specific kinetic energy.
    Both senses of rotation contribute. Empty inputs, nonpositive total
    energy and nonfinite results raise ValueError.

    References
    ----------
    .. [1] Sales, L. V., et al. 2010, MNRAS, 409, 1541

    Examples
    --------
    For stars on circular orbits in the xy plane, use the rest frame.

    >>> from pynbodyext.properties import KappaRot
    >>> import numpy as np
    >>> value = KappaRot()(stars)
    >>> assert np.isclose(value, 1)
    """

    signature_name = "pynbodyext.properties.KappaRot"
    signature_version = 1

    def calculate(self, sim: SimSnap, params: Any = None) -> float:
        """Divide the total azimuthal kinetic energy by the selection's total kinetic energy."""
        if len(sim) == 0:
            self.warning("KappaRot received an empty particle snapshot")
            raise ValueError("Cannot compute kappa_rot for an empty particle snapshot.")

        rotational, kinetic = _specific_energies(sim)
        mass = np.asarray(sim["mass"], dtype=float)
        Krot = np.sum(mass * rotational)
        K = np.sum(mass * kinetic)

        if not np.isfinite(Krot):
            self.warning(f"KappaRot rotational kinetic energy is non-finite: {Krot}")
            raise ValueError(f"Rotational kinetic energy is non-finite: {Krot}.")
        if not np.isfinite(K) or K <= 0.0:
            self.warning(f"KappaRot total kinetic energy is invalid: {K}")
            raise ValueError(f"Total kinetic energy must be finite and positive, got {K}.")

        value = Krot / K
        if not np.isfinite(value):
            self.warning(f"KappaRot result is non-finite: {value}")
            raise ValueError(f"kappa_rot is non-finite: {value}.")
        return float(value)


@PropertyBase.dataclass
class KappaRotMean(PropertyBase[float]):
    """Average the azimuthal energy fraction over particles with equal weights.

    Returns
    -------
    float
        ``.run(sim).value`` returns the unweighted average of the individual
        fractions.

    See Also
    --------
    KappaRot : Use the ratio of energy sums.

    Notes
    -----
    Use mean(vcxy²/(2 ke)) on a centred, face-on sample after subtracting
    bulk motion. Here ke is specific kinetic energy. Each particle counts
    equally regardless of mass. Zero-speed rows can make the mean undefined.

    Examples
    --------
    Use stars on nonstationary circular orbits in the xy plane.

    >>> from pynbodyext.properties import KappaRotMean
    >>> import numpy as np
    >>> value = KappaRotMean()(stars)
    >>> assert np.isclose(value, 1)
    """

    signature_name = "pynbodyext.properties.KappaRotMean"
    signature_version = 1

    def calculate(self, sim: SimSnap, params: Any = None) -> float:
        """Take the unweighted mean of individual particles' azimuthal kinetic energy fractions."""
        krot, ke = _specific_energies(sim)
        ratio = krot / ke
        return float(np.mean(ratio))


@PropertyBase.dataclass
class VirialRadius(PropertyBase[float]):
    """Find the spherical overdensity radius of a centred halo.

    Parameters
    ----------
    overdensity : float, default: 178.
        Overdensity threshold for defining the virial radius.
    rho_def : {"critical", "matter"}, default: "critical"
        Whether the overdensity is relative to the critical density or the mean matter density.
    root : {"unique", "inner", "outer"}, default: "unique"
        Require one solution, or choose the smallest or largest admissible radius.

    Returns
    -------
    float
        ``.run(sim).value`` returns a radius in the input position units.

    See Also
    --------
    RotationCurve : Inspect the enclosed mass at fixed radii.

    Notes
    -----
    pynbody searches for 3 M(<r)/(4 pi r³) equal to the threshold times
    the reference density at the snapshot redshift. Supply cosmological
    metadata, unit-bearing masses and positions, and sufficient radial
    coverage. Changing the particle selection changes the enclosed mass.
    The search spans twice the outermost particle radius. Each discrete
    mass shell can admit another solution. Multiple roots raise by default.
    Check the sample coverage independently, especially beyond the last shell.

    Examples
    --------
    Use a centred z=0 sample in kpc with two 1e7 Msol stars each at 1 and 3 kpc.

    >>> from pynbodyext.properties import VirialRadius
    >>> stars.properties.update(a=1.0, h=0.7, omegaM0=0.3, omegaL0=0.7)
    >>> radius = VirialRadius(overdensity=1000)(stars)
    >>> assert 3 < radius < 6
    """

    signature_name = "pynbodyext.properties.VirialRadius"
    signature_version = 1

    overdensity: float = 178.0
    rho_def: Literal["critical", "matter"] = "critical"
    root: Literal["unique", "inner", "outer"] = "unique"

    def __post_init__(self) -> None:
        if finite_number(self.overdensity, "overdensity") <= 0:
            raise ValueError("overdensity must be positive.")
        if self.root not in ("unique", "inner", "outer"):
            raise ValueError("root must be unique, inner or outer.")
        if self.rho_def not in ("critical", "matter"):
            raise ValueError(f"Invalid rho_def: {self.rho_def}. Expected one of ['critical', 'matter'].")

    def calculate(self, sim: SimSnap, params: Any = None) -> float:
        """Find the radius enclosing the requested mean overdensity relative to the chosen reference density."""
        position, mass = sim["pos"], sim["mass"]
        if not units.has_units(position) or not units.has_units(mass):
            raise ValueError("Spherical overdensity requires position and mass units.")
        context = sim.conversion_context()
        position.units.ratio("kpc", **context)
        mass.units.ratio("Msol", **context)
        z = sim.properties["z"]
        density_unit = mass.units / position.units**3
        if params.rho_def == "critical":
            reference = rho_crit(sim, z=z, unit=density_unit)
        else:
            reference = sim.properties["omegaM0"] * rho_crit(sim, z=0, unit=density_unit) * (1 + z) ** 3
        # Use the same represented radii as pynbody's strict M(<r) test.
        radii = sim["r"].in_units(position.units)
        roots, limit = overdensity_roots(radii, mass, params.overdensity * reference)
        if not len(roots):
            raise ValueError("No spherical overdensity radius within twice the outermost particle radius.")
        if len(roots) > 1:
            if params.root == "unique":
                candidates = np.array2string(roots[:, 1], precision=12, threshold=12)
                raise ValueError(
                    f"Multiple spherical overdensity radii {candidates} in {position.units}. "
                    "Choose root='inner' or root='outer'."
                )
            return float(roots[0 if params.root == "inner" else -1, 1])

        lower, exact, upper = roots[0]
        if exact == upper:
            return float(exact)
        # Bisection assumes monotonicity. An empty central cavity or a jump
        # can lead away from the unique solution even with sufficient coverage.
        try:
            radius = virial_radius(sim, overden=params.overdensity, rho_def=params.rho_def, r_max=limit)
        except ValueError as exc:
            if "Bisection algorithm did not converge" not in str(exc):
                raise
        else:
            if lower < radius <= upper and abs((exact / radius) ** 3 - 1) < 1e-3:
                return float(radius)
        return float(exact)


@PropertyBase.dataclass
class SpinParam(PropertyBase[float]):
    """Measure the Bullock spin parameter of a centred halo.

    Returns
    -------
    float
        ``.run(sim).value`` returns the dimensionless spin magnitude.

    See Also
    --------
    AngMomVec : Measure the dimensional angular momentum.

    Notes
    -----
    Use pynbody's spin_parameter, |J| / sqrt(2 G M³ R), where M is the
    total mass and R the maximum three-dimensional particle radius [1]_.
    Centre and remove bulk velocity before measuring. The input selection
    sets the halo boundary. Supply positive mass and nonzero extent.

    References
    ----------
    .. [1] Bullock, J. S., et al. 2001, MNRAS, 321, 559

    Examples
    --------
    For centred stars on prograde circular orbits, check the sign of the result.

    >>> from pynbodyext.properties import SpinParam
    >>> spin = SpinParam()(stars)
    >>> assert spin > 0
    """

    signature_name = "pynbodyext.properties.SpinParam"

    def calculate(self, sim: SimSnap, params: Any = None) -> float:
        """Return the spin parameter lambda' of a centered halo."""
        from pynbody.analysis.angmom import spin_parameter

        return spin_parameter(sim)


@PropertyBase.dataclass
class PatternSpeed(PropertyBase[SimArray]):
    """Measure the instantaneous rotation rate of the sample's planar inertia axes.

    Use a centred stellar selection in the xy plane, with ``mass``, ``pos``
    and rest-frame ``vel``. All selected particles contribute to one tensor.

    Returns
    -------
    pynbody.array.SimArray
        ``.run(sim).value`` is a scalar angular rate about +z in the input
        velocity divided by the input length unit, positive from +x to +y.

    See Also
    --------
    pynbodyext.properties.FourierModes : Compare inertia and harmonic rates by ring.
    pynbodyext.properties.DehnenBar : Measure a smooth-window rate with errors.

    Notes
    -----
    With ``z = x + i y`` and ``Q = sum(M z^2)``, the orientation is half
    the argument of Q. Differentiating at fixed mass gives
    ``Omega = Im(sum(M z (vx + i vy)) / Q)`` [1]_. The implementation
    uses real moments and includes radial motion. It makes no bar
    detection or radial cut. When Q vanishes the orientation is undefined
    and the unguarded division can yield NaN. Nearly circular samples
    can have unstable rates.

    References
    ----------
    .. [1] Pfenniger, D., & Romero-Gómez, M. 2023, A&A, 673, A36, Eq. 46.

    Examples
    --------
    For a face-on stellar sample ``sim``, request a common physical unit.

    >>> from pynbodyext.extensions.properties.generic import PatternSpeed
    >>> omega = PatternSpeed().run(sim).value.in_units("km s^-1 kpc^-1")
    >>> omega.shape
    ()
    """

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Differentiate the planar second moments to obtain the instantaneous principal-axis rotation rate."""
        Ixx = (sim["mass"] * sim["x"] * sim["x"]).sum()
        Iyy = (sim["mass"] * sim["y"] * sim["y"]).sum()
        Ixy = (sim["mass"] * sim["x"] * sim["y"]).sum()
        I_minus = 1 / 2 * (Ixx - Iyy)
        d_Ixy = (sim["mass"] * (sim["x"] * sim["vy"] + sim["y"] * sim["vx"])).sum()
        d_I_minus = (sim["mass"] * (sim["x"] * sim["vx"] - sim["y"] * sim["vy"])).sum()

        omega_Iz = 1 / 2 * (I_minus * d_Ixy - d_I_minus * Ixy) / (I_minus * I_minus + Ixy * Ixy)
        omega_Iz.sim = sim.ancestor
        return omega_Iz
