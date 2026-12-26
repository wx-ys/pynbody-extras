"""Supply aligned scalar projections and two stellar RGB views for zoom_panels.py."""

from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

if __package__:
    from ._box_maps import LENGTH, SHIFT, SURFACE
else:
    from _box_maps import LENGTH, SHIFT, SURFACE

REGION = np.array([0.115, 0.104, 0.092])
ZOOM_WIDTH = 5.0  # cMpc/h
GALAXY_WIDTH = 50.0  # proper kpc


def synthetic(resolution=384):
    """Illustrate the six fields with seeded filaments and a spiral disc at z=0."""
    box, h, radius = 35.0, 0.6774, 0.23
    region_center = (0.5 + np.array(SHIFT)) * box
    center = region_center + [0.08, -0.23, 0.6]
    u = (np.arange(resolution) + 0.5) / resolution - 0.5
    xx, yy = np.meshgrid(u, u)

    def density(origin, width, floor):
        # Evaluate the same structures at the detector spacing of each view.
        x = origin[0] + width * xx - center[0]
        y = origin[1] + width * yy - center[1]
        rng = np.random.default_rng(99)

        def noise(scale):
            return map_coordinates(rng.normal(size=(64, 64)), [y / scale, x / scale], mode="grid-wrap")

        field = noise(2.1) + 0.22 * noise(0.55) + 0.05 * noise(0.11)
        ridges = np.exp(-0.5 * (field / 0.16) ** 2)
        knots = 0.38 * noise(1.4) + 0.22 * noise(0.32) + 0.12 * noise(0.05)
        return floor * 10 ** (0.95 * ridges + knots) + 4e8 / (1 + (x * x + y * y) / 0.018**2)

    def disc(width, tilt):
        x, y = xx * width, yy * width / tilt
        r = np.hypot(x, y)
        phase = 2 * np.arctan2(y, x) - 4 * np.log1p(r)
        arms = np.exp(3 * (np.cos(phase) - 1))
        warm = np.exp(-r / 9) + 0.8 * np.exp(-r / 2)
        knots = np.random.default_rng(7).gamma(1.1, 0.6, size=r.shape)
        cool = (0.35 + knots) * arms * np.exp(-r / 15)
        return np.clip(warm[..., None] * [1.0, 0.77, 0.48] + cool[..., None] * [0.4, 0.75, 1.0], 0, 1)

    return {
        "source": "synthetic",
        "n": resolution,
        "boxsize": box,
        "a": 1.0,
        "h": h,
        "z": 0.0,
        "gyr": 13.8,
        "kpc": 1000 / h,
        "center": center,
        "radius": radius,
        "region_center": region_center,
        "region_size": REGION * box,
        "m200": 1.3e12,
        "m_star": 5e10,
        "m_gas": 2e10,
        "m_bh": 6e7,
        "box": density([box / 2, box / 2], box, 5e5),
        "slab": density([box / 2, box / 2], box, 4e4),
        "zoom": density(region_center, ZOOM_WIDTH, 4e4),
        "halo": density(center, 6 * radius, 4e4),
        "group": disc(2 * radius * 1000 / h, 0.45),
        "galaxy": disc(GALAXY_WIDTH, 1.0),
    }


def save(path, data):
    """Keep the six arrays and their geometry together for layout experiments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(stream, **data)


def read(path):
    """Replay this example's arrays and metadata with no snapshot access."""
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def _dm_maps(sim, focus, radius, region_center, region_size, n, *, approximate=False):
    """The same z-slab selection is used for both slice and zoom."""
    from pynbody.sph.renderers import make_render_pipeline

    box = float(sim.properties["boxsize"])
    dm = sim.dm
    slab = dm[np.abs(np.asarray(dm["z"]) - region_center[2]) < region_size[2] / 2]

    def project(particles, width, local=False):
        renderer = make_render_pipeline(
            particles,
            quantity="rho",
            width=float(width),
            resolution=n,
            out_units=SURFACE,
            threaded=True,
            approximate_fast=local and approximate,
            restrict_depth=local,
        )
        return np.asarray(renderer.render())

    maps = {}
    # Coordinates in [0, L) are translated by -L/2 for a centred camera.
    with sim.translate(np.full(3, -box / 2)):
        maps["box"] = project(dm, box)
        # Keep indexed arrays across threads and levels only within this frame.
        with slab.immediate_mode:
            maps["slab"] = project(slab, box)
    with sim.translate(-region_center), slab.immediate_mode:
        maps["zoom"] = project(slab, ZOOM_WIDTH, local=True)
    with sim.translate(-focus):
        maps["halo"] = project(dm, 6 * radius, local=True)
    return maps


def _spin(region, focus, kpc):
    """Average unit angular momenta within 5 proper kpc, keeping the bulk velocity."""
    import pynbody

    core = region[pynbody.filt.Sphere(5 / kpc, focus)]
    for family, tag in ((core.gas, "gas"), (core.star, "star"), (core, "all")):
        if len(family) <= 5:
            continue
        xyz = np.asarray(family["pos"]) - focus
        j = np.cross(xyz, np.asarray(family["vel"]))
        mod = np.linalg.norm(j, axis=1)
        ok = np.isfinite(mod) & (mod > 0)
        if ok.sum() > 5:
            spin = (j[ok] / mod[ok, None]).mean(axis=0)
            if np.linalg.norm(spin) > 0:
                return spin / np.linalg.norm(spin), tag
    raise ValueError("The 5 kpc aperture has no usable angular momentum.")


def _stellar_rgb(snap, width, n, dynamic_range, *, approximate):
    """Use the dust-free pynbody I/V/U convention with explicit per-call sampling."""
    from pynbody.sph.renderers import make_render_pipeline

    # stars.render uses a process-wide default for approximation. Set the
    # sampling once on the pipeline for all three bands of this star sample.
    renderer = make_render_pipeline(
        snap.s, quantity="I_lum_den", width=float(width), resolution=n, out_units="pc^-2", approximate_fast=approximate
    )
    flux = [np.asarray(renderer.render()) * 0.5]
    for field in ("V_lum_den", "U_lum_den"):
        renderer.set_quantity(field)
        flux.append(np.asarray(renderer.render()))

    # Surface brightness in negative mag/arcsec². An arcsecond at the
    # absolute-magnitude distance of 10 pc subtends this area in pc².
    with np.errstate(divide="ignore"):
        brightness = 2.5 * np.log10(np.stack(flux, axis=-1) * (10 * np.pi / 648000) ** 2)
    # Match stars.render's bright limit without sorting the entire image.
    pixels = brightness.reshape(-1, 3)
    rank = -len(pixels) // 5000
    brightest = np.partition(pixels, rank, axis=0)[rank].max()
    if np.isneginf(brightest):
        brightest = pixels.max()
        if np.isneginf(brightest):
            return np.zeros_like(brightness, dtype=np.float32)
    faintest = brightest - 2.5 * dynamic_range
    return np.clip((brightness - faintest) / (brightest - faintest), 0, 1).astype(np.float32, copy=False)


def _starlight(region, focus, kpc, radius, spin, n, *, approximate=False):
    """Isolate stellar particles for age conversion and rotate only the local view."""
    import pynbody
    from pynbody.array import SimArray

    raw = region.star
    aform = np.asarray(raw["aform"])
    # A nonpositive TNG formation factor marks a wind particle.
    ok = (aform > 0) & (aform <= region.properties["a"] + 1e-6)
    xyz = (np.asarray(raw["pos"])[ok] - focus) * kpc
    masses = np.asarray(raw["mass"].in_units("Msol"))[ok]
    metals = np.asarray(raw["metals"])[ok]
    ages = region.properties["time"].ratio("Gyr", **region.conversion_context())
    ages = ages - np.asarray(pynbody.analysis.cosmology.age(region, 1 / aform[ok] - 1))

    def render(take, local, width, dynamic_range):
        # Detached stars let pynbody build a tree over the actual luminous sample.
        if len(local) <= pynbody.config["sph"]["smooth-particles"]:
            raise ValueError("Too few stars in the selected region to render stellar light.")
        snap = pynbody.new(star=len(local))
        snap["pos"] = SimArray(local, "kpc")
        snap["mass"] = SimArray(masses[take], "Msol")
        snap["metals"] = SimArray(metals[take], "1")
        snap["age"] = SimArray(np.maximum(ages[take], 1e-9), "Gyr")
        return _stellar_rgb(snap, width, n, dynamic_range, approximate=approximate)

    group = render(slice(None), xyz, 2 * radius * kpc, 3)
    take = np.linalg.norm(xyz, axis=1) < 1.5 * GALAXY_WIDTH
    faceon = pynbody.analysis.angmom.calc_faceon_matrix(spin.copy())
    galaxy = render(take, xyz[take] @ faceon.T, GALAXY_WIDTH, 4)
    return {"group": group, "galaxy": galaxy, "faceon": faceon}


def measure(snapshot, resolution=1000, *, approximate=False):
    """Project all six views at full resolution or use the earlier multilevel zoom and stellar projections."""
    import pynbody
    from pynbody.analysis import halo

    sim = pynbody.load(str(snapshot))
    sim.physical_units(LENGTH)
    box = float(sim.properties["boxsize"])
    ctx = sim.conversion_context()
    kpc = pynbody.units.Unit(LENGTH).ratio("kpc", **ctx)
    region_center = (0.5 + np.array(SHIFT)) * box
    region_size = REGION * box
    sim["pos"] += box * np.array(SHIFT)
    sim.wrap(convention="upper")
    low, high = region_center - region_size / 2, region_center + region_size / 2
    region = sim[pynbody.filt.Cuboid(x1=low[0], y1=low[1], z1=low[2], x2=high[0], y2=high[1], z2=high[2])]
    if len(region.dm) < 100 or not len(region.star):
        raise ValueError("Check the box shift and zoom selection for this snapshot.")
    focus = np.asarray(halo.center(region.dm, mode="ssc", return_cen=True)).copy()
    radius = float(halo.virial_radius(region, cen=focus, overden=200, rho_def="matter"))
    if (focus - radius < low).any() or (focus + radius > high).any():
        raise ValueError("The zoom selection does not contain the complete R200m sphere.")
    sph = region[pynbody.filt.Sphere(radius, focus)]
    small = region[pynbody.filt.Sphere(radius / 8, focus)]

    def mass(x):
        return float(np.asarray(x["mass"].in_units("Msol"), dtype=float).sum()) if len(x) else 0.0

    m200 = mass(sph)
    m_star = mass(small.star[np.asarray(small.star["aform"]) > 0])
    m_gas = mass(small.gas)
    m_bh = mass(small.bh)
    spin, family = _spin(region, focus, kpc)
    data = {
        "source": str(snapshot),
        "approximate": approximate,
        "n": resolution,
        "boxsize": box,
        "a": ctx["a"],
        "h": ctx["h"],
        "z": sim.properties["z"],
        "gyr": sim.properties["time"].ratio("Gyr", **ctx),
        "kpc": kpc,
        "center": focus,
        "radius": radius,
        "region_center": region_center,
        "region_size": region_size,
        "m200": m200,
        "m_star": m_star,
        "m_gas": m_gas,
        "m_bh": m_bh,
        "spin": spin,
        "spin_family": family,
    }
    data.update(_starlight(region, focus, kpc, radius, spin, resolution, approximate=approximate))
    data.update(_dm_maps(sim, focus, radius, region_center, region_size, resolution, approximate=approximate))
    return data
