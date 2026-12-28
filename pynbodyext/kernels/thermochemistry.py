"""Hydrogen ionization balance and empirical molecular fractions on physical arrays."""

from __future__ import annotations

import numpy as np
from pynbody import units

# Rahmati et al. (2013), Table 2. Entries at integer redshifts 0 through 5.
# Rates in 10^-12 s^-1, spectrum-averaged cross sections in 10^-18 cm^2.
UV_BACKGROUNDS = {
    "HM01": ((0.0834, 0.739, 1.50, 1.16, 0.792, 0.543), (3.27, 2.76, 2.55, 2.49, 2.45, 2.45)),
    "HM12": ((0.0227, 0.342, 0.898, 0.874, 0.614, 0.457), (2.68, 2.62, 2.61, 2.61, 2.60, 2.58)),
    "FG09": ((0.0399, 0.303, 0.600, 0.553, 0.431, 0.352), (2.59, 2.37, 2.27, 2.15, 2.02, 1.94)),
}
PROTON = units.m_p.in_units("g")
PC_CM = units.pc.in_units("cm")


def hydrogen_nuclei(density: np.ndarray, hydrogen: np.ndarray) -> np.ndarray:
    """Return H nuclei per cm³ from gas density in g/cm³ and hydrogen mass fraction."""
    return hydrogen * density / PROTON


def species_density(name: str, nuclei: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """A molecular number counts two hydrogen nuclei."""
    return nuclei * fraction / (2 if name == "nH2" else 1)


def species_mass(mass: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Apply a mass fraction relative to its reservoir, including both nuclei of H2."""
    return mass * fraction


def ionized_fraction(neutral: np.ndarray) -> np.ndarray:
    """Complement the stored total neutral fraction, including neutral molecules."""
    return 1 - neutral


def background_rate(name: str, redshift: float) -> tuple[float, float]:
    """Interpolate log photoionization rate and linear cross section in redshift."""
    if not 0 <= redshift <= 5:
        raise ValueError("Background redshift must be in [0, 5].")
    rates, cross_sections = UV_BACKGROUNDS[name]
    z = np.arange(len(rates))
    return float(1e-12 * np.exp(np.interp(redshift, z, np.log(rates)))), float(
        1e-18 * np.interp(redshift, z, cross_sections)
    )


def attenuate(
    density: np.ndarray, temperature: np.ndarray, incident: np.ndarray, cross_section: float, *, z0: bool
) -> np.ndarray:
    """Attenuate an incident ionizing background, excluding local sources."""
    if z0:
        # Separate converged low-redshift calibration in Table A2.
        ratio = density / 10**-2.56
        return incident * (0.99 * (1 + ratio**2.83) ** -1.86 + 0.01 * (1 + ratio) ** -0.51)
    # Equations 13–14 with gas fraction 0.17. A zero incident rate stays zero.
    threshold = (
        6.73e-3 * (cross_section / 2.49e-18) ** (-2 / 3) * (temperature / 1e4) ** 0.17 * (incident / 1e-12) ** (2 / 3)
    )
    ratio = np.divide(density, threshold, out=np.zeros_like(density), where=threshold > 0)
    return incident * (0.98 * (1 + ratio**1.64) ** -2.28 + 0.02 * (1 + ratio) ** -0.84)


def hydrogen_balance(
    density: np.ndarray, temperature: np.ndarray, photo: np.ndarray, heat: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Pure-H Case A equilibrium and optional volumetric rates for a heat yield in eV."""
    # Rahmati et al. (2013) A3–A8. Work in s^-1 and rationalize the
    # physical root. Neither trace population requires subtracting from one.
    q = 315614 / temperature
    recombination = density * 1.269e-13 * q**1.503 / (1 + (q / 0.522) ** 0.47) ** 1.923
    collisional = (
        density * 1.17e-10 * np.sqrt(temperature) * np.exp(-157809 / temperature) / (1 + np.sqrt(temperature / 1e5))
    )
    loss = collisional + photo
    # For x = nHII / nH the derivative of dx/dt at the stable root
    # equals minus the square root of the quadratic discriminant.
    restoring = np.hypot(loss, 2 * np.sqrt(photo) * np.sqrt(recombination))
    ionized = loss + restoring
    total = 2 * recombination + ionized
    hi, hii = 2 * recombination / total, ionized / total
    result = {"HI": hi, "HII": hii, "electron_abundance": hii, "photo_rate": photo, "restoring_rate": restoring}
    if heat is not None:
        # Excitation and free-free emission as in Katz et al. (1996), Table 1.
        # Use the ionization events from this balance, with 13.6 eV lost
        # per collision. Recombination removes only electron kinetic energy.
        ev = units.eV.in_units("erg")
        excitation = 7.5e-19 * np.exp(-118348 / temperature) / (1 + np.sqrt(temperature / 1e5))
        gaunt = 1.1 + 0.34 * np.exp(-((5.5 - np.log10(temperature)) ** 2) / 3)
        free_free = 1.42e-27 * np.sqrt(temperature) * gaunt
        # Hui & Gnedin (1997), Appendix A, Case A H II cooling.
        recomb_loss = 1.778e-29 * temperature * q**1.965 / (1 + (q / 0.541) ** 0.502) ** 2.697
        electrons = density * hii
        result["cooling"] = electrons * (
            hi * (density * excitation + 13.6 * ev * collisional) + electrons * (recomb_loss + free_free)
        )
        result["heating"] = density * hi * photo * heat * ev
    return result


def ideal_temperature(energy: np.ndarray, hydrogen: np.ndarray, electrons: np.ndarray) -> np.ndarray:
    """Monatomic gas with all non-hydrogen mass assigned to helium."""
    mean_mass = 4 * PROTON / (1 + 3 * hydrogen + 4 * hydrogen * electrons)
    return (2 / 3) * energy * mean_mass / units.k.in_units("erg K^-1")


def molecular_column(
    column: np.ndarray, dust: np.ndarray, radiation: np.ndarray, resolution: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Atomic and molecular shares of neutral nuclei, following Diemer et al. (2018), C2–C10."""
    atomic, molecular = np.ones_like(column), np.zeros_like(column)
    # Dust-mediated molecules only. The empirical fits are uncertain at low dust.
    active = (dust > 0) & (column > 0)
    d, u = dust[active], radiation[active]
    sigma = column[active] * (PROTON * PC_CM**2 / units.Msol.in_units("g"))
    if resolution is None:
        s = 0.04 / (d + 0.0015 * np.log1p((3 * u) ** 1.7))
        alpha = 2.5 * u / (1 + (u / 2) ** 2)
        g = (1 + alpha * s + s**2) / (1 + s)
        factor = np.log1p(g * d ** (3 / 7) * (u / 15) ** (4 / 7))
        critical = 20 * factor ** (4 / 7) / (d * np.sqrt(1 + u * d**2))
        # Factor 1 - (1 - b)^2 to retain trace H I at high surface density.
        b = critical / (sigma + critical)
        atomic[active] = b * (2 - b)
        molecular[active] = (sigma / (sigma + critical)) ** 2
    else:
        from scipy.special import expit

        scale = resolution[active] / 100
        floor = 0.17 * (1 + 1 / (1 + scale**5))
        g = np.hypot(d, floor)
        root = np.sqrt(0.001 + 0.1 * u)
        critical = 50 * root / (g * (1 + 1.69 * root))
        slope = 0.5 + 1 / (1 + np.sqrt(u * d**2 / 600))
        log_ratio = slope * (np.log(sigma) - np.log(critical))
        atomic[active], molecular[active] = expit(-log_ratio), expit(log_ratio)
    return atomic, molecular


def molecular_density(
    density: np.ndarray, metallicity: np.ndarray, radiation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Atomic and molecular shares from Polzin et al. (2024), equations 1–8, for dense gas."""
    from scipy.special import expit

    atomic, molecular = np.ones_like(density), np.zeros_like(density)
    active = (metallicity > 0) & (density > 0)
    n, d, u = density[active], metallicity[active], radiation[active]
    z = d / 0.0199
    a = 34.7 * u**0.32 - 2.25 * z**0.3
    transition = np.maximum(-53.9 * u**0.31 - a * np.log10(d) + z / 0.2, 0.1)
    q = 6 * 3.5e-17 * (z / 0.2) ** 1.3 * n * units.Myr.in_units("s")
    # f_m / (2 - f_m) with f_m = 1 - exp(-q).
    maximum = np.tanh(q / 2)
    x = 7.6 * z**0.25 * np.log(n / transition)
    with np.errstate(divide="ignore"):
        log_ratio = x - np.log(maximum) - 7.42
    # 1 - tanh(q/2) = 2 / (1 + exp(q)). Retain both atomic terms
    # when the maximum and the sigmoid independently approach one.
    atomic[active] = np.minimum(2 * expit(-q) + maximum * expit(-log_ratio), 1)
    molecular[active] = maximum * expit(log_ratio)
    return atomic, molecular
