"""Supply the same four comoving maps to both partition examples."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from pynbodyext import viz

LENGTH = "Mpc a h^-1"
SURFACE = "Msol a^-2 kpc^-2"
MAGNETIC = "g^1/2 cm^-1/2 s^-1 h a^-2"
UNITS = {"D": SURFACE, "G": SURFACE, "T": "K", "B": MAGNETIC}
SHIFT = (0.125, 0.15625, 0.3671875)
MAGNETIC_FACTOR = 2.6e-6


def _images(arrays, half, a, h):
    """Restore this example's common square detector and unit conventions."""
    return {
        key: viz.ImageData(
            arrays[key],
            extent=(-half, half, -half, half),
            x_units=LENGTH,
            y_units=LENGTH,
            units=unit,
            conversion_context={"a": a, "h": h},
            label=key,
        )
        for key, unit in UNITS.items()
    }


def synthetic(resolution=384):
    """Build illustrative fields at z=0 on a 35 cMpc/h square with a fixed seed."""
    rng = np.random.default_rng(99)

    def noise(scale):
        field = gaussian_filter(rng.normal(size=(resolution, resolution)), resolution / scale, mode="wrap")
        return (field - field.mean()) / field.std()

    # Trace ridges along the zero crossings of a smooth random field.
    ridges = np.exp(-0.5 * (noise(18) / 0.19) ** 2)
    contrast = 0.42 * noise(13) + 0.24 * noise(46) + 0.14 * noise(164) + 0.8 * ridges
    gas = gaussian_filter(contrast, resolution / 175, mode="wrap")
    arrays = {
        "D": 10 ** (5.81 + contrast),
        "G": 10 ** (5.20 + gas),
        "T": 10 ** (4.8 + 1.19 * gas),
        "B": 10 ** (-11.5 + 3.23 * gas),
    }
    return _images(arrays, half=17.5, a=1.0, h=0.6774), 0.0, 13.8


def load_snapshot(snapshot, resolution):
    """Prepare the shifted box and detector shared by the example and benchmark."""
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D

    sim = pynbody.load(str(snapshot))
    sim["pos"] = sim["pos"] + SimArray(SHIFT, units=sim.properties["boxsize"])
    sim.wrap(convention="upper")
    sim.physical_units(LENGTH)
    # This run's MagneticField has no unit attributes. Check the assumed
    # factor in G h/a² before applying the example to a different run.
    b = np.asarray(sim.gas["MagneticField"])
    sim.gas["Bmag"] = SimArray(np.sqrt((b**2).sum(axis=1)) * MAGNETIC_FACTOR, MAGNETIC)

    half = float(sim.properties["boxsize"]) / 2
    opts = {"vmin": -half, "vmax": half, "nbins": resolution}
    plane = Bin1D("x", **opts) @ Bin1D("y", **opts)

    return sim, plane


def gas_images(view):
    """Project three fields on the same gas sample."""
    gas = view.query("mass.density", "temp.mean@mass", "Bmag.mean@mass")
    return {
        "G": gas["mass.density"].in_units(SURFACE).image,
        "T": gas["temp.mean@mass"].image,
        "B": gas["Bmag.mean@mass"].image,
    }


def measure(snapshot, resolution=1000, *, workers=None, cache=None):
    """Project the periodic box, optionally reusing verified smoothing lengths."""
    sim, plane = load_snapshot(snapshot, resolution)

    def sph(family):
        return plane(family).sph_render(wrap=True, sampling="pynbody", workers=workers, cache=cache)

    dm = sph(sim.dm)["mass.density"].in_units(SURFACE).image
    maps = {"D": dm, **gas_images(sph(sim.gas))}
    gyr = sim.properties["time"].ratio("Gyr", **sim.conversion_context())
    return maps, float(sim.properties["z"]), float(gyr)


def save(path, maps, z, gyr, *, snapshot=None):
    """Save these four full-box measurements and the epoch for repeated plots."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dm = maps["D"]
    metadata = {"engine": "synthetic"}
    if snapshot is not None:
        metadata = {"engine": "bins", "source": str(snapshot), "shift": SHIFT, "magnetic_factor": MAGNETIC_FACTOR}
    with path.open("wb") as stream:
        np.savez(
            stream,
            **{key: maps[key].data for key in UNITS},
            half=dm.extent[1],
            a=dm.conversion_context["a"],
            h=dm.conversion_context["h"],
            z=z,
            gyr=gyr,
            **metadata,
        )


def read(path):
    """Load the example's NPZ bundle without touching the snapshot."""
    with np.load(path, allow_pickle=False) as data:
        maps = _images(data, float(data["half"]), float(data["a"]), float(data["h"]))
        return maps, float(data["z"]), float(data["gyr"])
