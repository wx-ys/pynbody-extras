"""Compare a peak-ring bar measurement with a fixed window on a synthetic stellar disc."""

from typing import Any

import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline, ValueCodec
from pynbodyext.properties import BarStructure, DehnenBar, FourierModes, bar_structure
from pynbodyext.extensions.properties.generic import PatternSpeed

RATE = "km s^-1 kpc^-1"


def synthetic_disc() -> SimSnap:
    """Place eight stars on each of four centred, face-on rings with no bulk motion."""
    sim = pynbody.new(star=32, gas=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    r = np.repeat([1, 2, 3, 4], 8)
    theta = np.tile(np.arange(8) * np.pi / 4, 4)
    phi = theta + np.pi / 6
    x, y = r * np.cos(phi), r * np.sin(phi)
    omega = np.where(r == 2, 30, 20)
    a2 = np.repeat([0.25, 0.40, 0.30, 0.05], 8)
    stars = sim.star
    stars["pos"][:] = np.column_stack((x, y, np.zeros_like(x)))
    stars["vel"][:] = np.column_stack((-omega * y, omega * x, np.zeros_like(x)))
    stars["mass"][:] = 1 + 2 * a2 * np.cos(2 * theta)
    # A massive gas particle would dominate the peak if we selected the whole snapshot.
    sim.gas["pos"][:] = [4, 0, 0]
    sim.gas["mass"][:] = 100
    return sim


def measure(sim: SimSnap, *, pattern_speed: bool) -> dict[str, Any]:
    """Compare the available routes for stars already in the centred xy disc frame."""
    rings = Bin1D("rxy", edges=SimArray([0.5, 1.5, 2.5, 3.5, 4.5], "kpc"))
    # The runtime resolves this Bin1D dependency to the BinNDResult seen by mypy.
    modes = FourierModes(rings, modes=(2,), pattern_speed=pattern_speed)  # type: ignore[arg-type]
    columns = ["A2", "angle2"]
    outputs: dict[str, CalculatorBase[Any, Any]] = {"modes": modes, "bar": BarStructure(source=modes)}
    if pattern_speed:
        columns.append("pattern_speed2")
        # This tiny disc cannot pass automatic detection. A supplied window tests
        # a different question, the measurable harmonic within a known region.
        outputs["auto"] = DehnenBar()
        outputs["fixed"] = DehnenBar(region=(0.5, 3.5, 2.0))
        outputs["inertia"] = PatternSpeed()
    # Retain just these grid columns for a second, particle-free analysis.
    outputs["columns"] = rings.select(*columns)
    return Pipeline(outputs).run(sim.star).value


def main() -> None:
    """Show the measured speeds, saved inputs and three reasons to withhold a value."""
    print("Fields for the speed query", Bin1D("rxy", nbins=4).queries.describe("pattern_speed2")["particles"])
    result = measure(synthetic_disc(), pattern_speed=True)
    bar = result["bar"]
    if bar["detected"]:
        print(f"A2={bar['strength']:.2f}, angle={bar['angle'].in_units('deg'):.1f} deg, length={bar['length']:.1f} kpc")
    auto, fixed = result["auto"], result["fixed"]
    if not auto.detected:
        print("Automatic Dehnen search", auto.reason)
    if fixed.detected:
        print(f"Fixed Dehnen window {fixed.pattern_speed:.3f} +/- {fixed.pattern_speed_error:.3f} {RATE}")
    print(f"Whole stellar sample inertia {result['inertia'].in_units(RATE):.3f} {RATE}")

    # Round-trip the two saved products in memory. Neither requires the snapshot.
    codec = ValueCodec(portable_only=True)
    saved, modes = codec.decode(codec.encode((result["columns"], result["modes"])))
    peak = saved.profile.bar(pattern_speed=True)
    if peak.detected:
        print(f"{peak.method} {peak.peak_pattern_speed:.1f} {RATE}")
    stricter = bar_structure(modes, min_bins=4)
    print(f"Require min_bins=4, detected={stricter['detected']}")
    morphology = saved.select("A2", "angle2")
    if "pattern_speed2" not in morphology.keys():
        print("No saved pattern_speed2. Shape only, detected=", morphology.profile.bar().detected, sep="")


if __name__ == "__main__":
    main()
