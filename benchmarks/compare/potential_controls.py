"""Independent analytic controls and source measures for potential validation.

Distances are in kpc and masses in solar masses. No fitted coefficients enter
the reference functions. The controls also support the fast regression tests.
"""

import numpy as np
from scipy.special import roots_legendre

from pynbodyext.kernels.orbit_units import GRAVITY

MASS = 1e10
BULGE = 0.22 * MASS, 0.18
DISK = MASS, 1.4, 0.115
HALO = 5 * MASS, 6.0


def _interval(n, hi):
    t, w = roots_legendre(n)
    return (t + 1) * hi / 2, w * hi / 2


def sphere(n, basis, scale=1.0, mass=MASS, *, seed=0, quadrature=False):
    """Generate independent unequal-mass draws or product quadrature."""
    if quadrature:
        if basis == "plummer":
            a, w = _interval(n, np.pi / 2)
            r = np.tan(a)
            w *= 3 * np.sin(a) ** 2 * np.cos(a)
        else:
            u, w = _interval(n, 1.0)
            r = u / (1 - u)
            w *= 2 * u
        mu, wm = roots_legendre(10)
        phi = np.arange(24) * (2 * np.pi / 24)
        index, j, k = np.indices((n, len(mu), len(phi))).reshape(3, -1)
        r, mu, phi, w = r[index], mu[j], phi[k], w[index] * wm[j]
    else:
        rng = np.random.default_rng(seed)
        u, v, p, w = rng.random((4, n))
        r = (u ** (-2 / 3) - 1) ** -0.5 if basis == "plummer" else np.sqrt(u) / (1 - np.sqrt(u))
        mu, phi, w = 2 * v - 1, p * 2 * np.pi, 0.5 + w
    s = np.sqrt(1 - mu**2)
    xyz = scale * r[:, None] * np.column_stack((s * np.cos(phi), s * np.sin(phi), mu))
    return xyz, w * (mass / w.sum())


def spherical_field(points, basis, scale=1.0, mass=MASS):
    """Spherical potential, Cartesian acceleration and density."""
    r = np.linalg.norm(points, axis=1)
    if basis == "plummer":
        inv = 1 / np.sqrt(r**2 + scale**2)
        return (
            -GRAVITY * mass * inv,
            -GRAVITY * mass * inv[:, None] ** 3 * points,
            3 * mass * scale**2 * inv**5 / (4 * np.pi),
        )
    d = r + scale
    if np.any(r == 0):
        raise ValueError("Hernquist density is singular at zero.")
    return (-GRAVITY * mass / d, -GRAVITY * mass * points / (r * d**2)[:, None], mass * scale / (2 * np.pi * r * d**3))


def dehnen_field(points, gamma):
    """Double power law with unit scale, inner slope -gamma and outer slope -4."""
    r = np.linalg.norm(points, axis=1)
    if not 0 <= gamma < 2 or (r == 0).any():
        raise ValueError("This control uses 0 <= gamma < 2 and positive radii.")
    u = r / (1 + r)
    phi = -GRAVITY * MASS * (1 - u ** (2 - gamma)) / (2 - gamma)
    acc = -GRAVITY * MASS * (u ** (3 - gamma) / r**3)[:, None] * points
    rho = (3 - gamma) * MASS / (4 * np.pi * r**gamma * (1 + r) ** (4 - gamma))
    return phi, acc, rho


def sectoral(points, b1=0.008, b2=0.014, angle1=-0.31, angle2=0.63):
    """Monopole plus two real rotated solid harmonics with positive density.

    For H_l homogeneous harmonic of degree l and t=(1+r²)^(-1/2),
    -Laplacian(H_l t^(2l+1)) = (2l+1)(2l+3) H_l t^(2l+5).
    The unperturbed term has H_0=1. The odd mode displaces the centre
    of mass in this fixed chart. The quadrupole breaks axial symmetry.
    """
    x, y, z = points.T
    t = (1 + x * x + y * y + z * z) ** -0.5
    c, s = np.cos(angle1), np.sin(angle1)
    a, b = np.cos(2 * angle2), np.sin(2 * angle2)
    zero = np.zeros_like(x)
    terms = (
        (1.0, np.ones_like(x), np.zeros_like(points)),
        (b1, c * x + s * y, np.column_stack((zero + c, zero + s, zero))),
        (b2, a * (x * x - y * y) + 2 * b * x * y, 2 * np.column_stack((a * x + b * y, b * x - a * y, zero))),
    )
    p, f, rho = np.zeros(len(x)), np.zeros_like(points), np.zeros(len(x))
    for degree, (weight, h, grad) in enumerate(terms):
        k = 2 * degree + 1
        scale = weight * t**k
        p -= h * scale
        f += (grad - k * (t * t * h)[:, None] * points) * scale[:, None]
        rho += k * (k + 2) * h * scale * t**4
    return p * GRAVITY * MASS, f * GRAVITY * MASS, rho * MASS / (4 * np.pi)


def injected(n=24, *, quadrature=True, seed=0, **modes):
    """Reweight the Plummer measure to the independent analytic density."""
    q, m = sphere(n, "plummer", quadrature=quadrature, seed=seed)
    m *= sectoral(q, **modes)[2] / spherical_field(q, "plummer")[2]
    assert np.min(m) > 0
    return q, m * (MASS / m.sum())


def disk_sources(nr=128, nphi=192):
    """Kuzmin sheet using R=a tan(u), dM/M=sin(u) du and uniform rings."""
    mass, scale, _ = DISK
    u, w = _interval(nr, np.pi / 2)
    r = scale * np.repeat(np.tan(u), nphi)
    phi = np.tile(2 * np.pi * np.arange(nphi) / nphi, nr)
    points = np.column_stack((r * np.cos(phi), r * np.sin(phi), np.zeros_like(r)))
    return points, np.repeat(mass * np.sin(u) * w / nphi, nphi)


def disk_field(points):
    """Exact Plummer-softened Kuzmin sheet, equivalent to a Miyamoto-Nagai field."""
    mass, a, eps = DISK
    x, y, z = points.T
    h = np.hypot(eps, z)
    r2 = x * x + y * y + (a + h) ** 2
    phi = -GRAVITY * mass / np.sqrt(r2)
    f = np.column_stack((x, y, (a + h) * z / h)) * (phi / r2)[:, None]
    rho = mass * eps**2 * (a * (x * x + y * y) + (a + 3 * h) * (a + h) ** 2) / (4 * np.pi * h**3 * r2**2.5)
    return phi, f, rho


def composite_field(points):
    """Two unsoftened spherical limits and the softened sheet."""
    return tuple(
        sum(parts)
        for parts in zip(
            spherical_field(points, "hernquist", BULGE[1], BULGE[0]),
            disk_field(points),
            spherical_field(points, "plummer", HALO[1], HALO[0]),
            strict=True,
        )
    )


def composite_sources(nr=128, nphi=192):
    """Three disjoint mass budgets with independently chosen scales and grids."""
    bulge = sphere(18, "hernquist", BULGE[1], BULGE[0], quadrature=True)
    halo = sphere(18, "plummer", HALO[1], HALO[0], quadrature=True)
    disk = disk_sources(nr, nphi)
    x, m = (np.concatenate(a) for a in zip(bulge, disk, halo, strict=True))
    i = np.arange(len(m))
    r = 0.25 * np.sinh(np.linspace(0, np.arcsinh(6 / 0.25), 41))
    z = 0.07 * np.sinh(np.linspace(-np.arcsinh(4 / 0.07), np.arcsinh(4 / 0.07), 41))

    def component(rows, basis, scale):
        return {"selection": rows, "candidates": {"scale_radius": scale, "basis": basis, "nmax": 0, "lmax": 0}}

    components = {
        "bulge": component(i < len(bulge[1]), "hernquist", BULGE[1]),
        "disk": {
            "selection": (i >= len(bulge[1])) & (i < len(m) - len(halo[1])),
            "softening": DISK[2],
            "candidates": [{"basis": "plummer", "nmax": 8, "lmax": 6, "symmetry": "axisymmetric"}]
            + [
                {"kind": "cylindrical", "radii": r[::skip], "heights": z[::skip], "nphi": 4, "theta": 0.0, "mmax": 0}
                for skip in (4, 2, 1)
            ],
        },
        "halo": component(i >= len(m) - len(halo[1]), "plummer", HALO[1]),
    }
    return x, m, components


def rings(shift=0.0, nphi=12):
    """Complete rings plus off-plane probes. Shift all radii and azimuths for validation."""
    a = (np.arange(nphi) + 0.13 + shift) * (2 * np.pi / nphi)

    def ring(r, z):
        return np.column_stack((r * (1 + shift / 4) * np.cos(a), r * (1 + shift / 4) * np.sin(a), np.full(nphi, z)))

    return {
        "core": np.vstack((ring(0.016, 0.001), ring(0.13, 0.0))),
        "bar": np.vstack((ring(0.46, -0.07), ring(0.77, 0.0), ring(1.12, 0.06))),
        "disk": np.vstack((ring(1.32, 0.035), ring(1.86, -0.082), ring(2.35, 0.13))),
        "outer": np.vstack((ring(0.008, 2.5), ring(3.33, -1.52), ring(4.25, 0.61))),
    }
