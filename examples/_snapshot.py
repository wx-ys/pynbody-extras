"""Build the four-particle Tipsy snapshot shared by the runnable examples."""

from pathlib import Path

import numpy as np
import pynbody
from pynbody.array import SimArray


def write_snapshot(directory: Path, number: int = 99):
    """Write a real file with explicit physical-unit metadata, then load it."""
    path = directory / f"snapshot_{number:03d}"
    (directory / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n", encoding="utf-8")
    sim = pynbody.new(dm=4)
    sim["pos"] = SimArray(np.arange(12.0).reshape(4, 3), "kpc")
    sim["vel"] = SimArray(np.zeros((4, 3)), "km s^-1")
    sim["mass"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol")
    sim.properties["time"] = 0.0
    sim.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(path))
    loaded = pynbody.load(str(path))
    loaded.physical_units()
    return loaded
