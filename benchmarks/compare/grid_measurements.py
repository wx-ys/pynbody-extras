"""Exercise fixed radial memberships, spin reuse and on-demand CGM mass on one checkout."""

import argparse
import sys
from pathlib import Path

from _comparison import load_source, timer


def calls_for(call):
    """Count one untimed invocation, including checkouts before the measurement module move."""
    counts = {"assign": 0, "spin": 0, "partition": 0, "extra_gas_reads": 0}

    def count(frame, event, arg):
        if event != "call":
            return
        name = frame.f_code.co_name
        module = frame.f_globals["__name__"].split(".")[-1].lstrip("_")
        if module == "executor" and name == "assign_particles":
            counts["assign"] += 1
        elif module == "spin" and name == "measure":
            counts["spin"] += 1
        elif module == "halo" and name in ("measure_cgm", "_partition"):
            counts["partition"] += 1
        elif name == "gas_scalar":
            field = frame.f_locals["field"]
            if isinstance(field, str) and field in ("rho", "ne", "nH"):
                counts["extra_gas_reads"] += 1

    previous = sys.getprofile()
    try:
        sys.setprofile(count)
        call()
    finally:
        sys.setprofile(previous)
    print("  " + " ".join(f"{key}={value}" for key, value in counts.items()))


def inputs(size):
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    rng = np.random.default_rng(411)

    def sample(family):
        sim = pynbody.new(**{family: size})
        del sim["pos"]
        sim["pos"] = SimArray(rng.normal(size=(size, 3)).astype("f4"), "kpc")
        sim["vel"].units, sim["mass"].units = "kpc Gyr^-1", "Msol"
        sim["vel"][:] = rng.normal(size=(size, 3))
        sim["mass"][:] = 1
        # A field coordinate of 1 kpc, with a slightly smaller double norm.
        sim["pos"][0] = sim["vel"][0] = [0.28, 0.96, 0]
        return sim

    gas, star = sample("gas"), sample("star")
    gas["temp"] = SimArray(np.full(size, 1e5), "K")
    gas["temp"][1::2] = 1e4
    gas["rho"] = SimArray(np.ones(size), "Msol kpc^-3")
    for field in ("ne", "nH"):
        gas[field] = SimArray(np.ones(size), "cm^-3")
    return gas, star


def run(size, repeats):
    import numpy as np

    from pynbodyext.calculate import Bin1D, Pipeline
    from pynbodyext.properties import DirectionalCGM, RadialTransport, SpinProfile, StellarPhotometry

    gas, star = inputs(size)
    edges = np.linspace(0, 5, 41)
    measure = timer({}, repeats)

    def timed(name, calc, sim, *, count=False):
        def call():
            return calc(sim)

        result = measure(name, call)
        if count:
            calls_for(call)
        return result

    # Print differences instead of aborting on old checkouts with different tie handling.
    radius = np.asarray(gas["r"], dtype=float)
    inside = (radius > 0) & (radius < edges[-1])
    pos = np.asarray(gas["pos"], dtype=float)
    vr = np.einsum("ij,ij->i", pos, np.asarray(gas["vel"])) / np.linalg.norm(pos, axis=1)
    expected = np.histogram(radius[inside], edges, weights=vr[inside])[0] / np.diff(edges)
    flux = timed("transport", RadialTransport(edges), gas)["mass_flux"][:, 0].in_units("Msol Gyr^-1")
    print("  max absolute flux error (Msol/Gyr)", np.max(np.abs(np.asarray(flux) - expected)))
    shell = timed("directional", DirectionalCGM(edges, np.eye(3), np.ones(3)), gas)
    print("  mismatched shells", np.count_nonzero(shell["count"].sum(axis=1) != np.histogram(radius[inside], edges)[0]))
    light = timed("photometry", StellarPhotometry(("mass",), edges), star)
    print("  mismatched rings", np.count_nonzero(light["count"] != np.histogram(np.asarray(star["rxy"]), edges)[0]))

    rings = Bin1D("rxy", edges=edges)
    spin = rings.queries.spin()
    a, b = spin.angle_deg, spin.retrograde_fraction
    shared = rings.with_active([a, b])
    pair = {"angle": shared[a], "retro": shared[b]}
    reference = timed("spin select", rings.select(a, b), star, count=True)
    for name, fields in (
        ("independent branches", {"angle": rings[a], "retro": rings[b]}),
        ("shared branches", pair),
        ("shared with Property", {**pair, "profile": SpinProfile([0, 0, 1], bins=shared)}),
    ):
        result = timed(name, Pipeline(fields), star, count=True)
        for key, column, query in (("angle", "angle_deg", a), ("retro", "retrograde_fraction", b)):
            np.testing.assert_allclose(result[key], reference[query], rtol=1e-13)
            if "profile" in result:
                np.testing.assert_allclose(result["profile"][column], reference[query], rtol=1e-13)

    shells = Bin1D("r", edges=edges, include_rightmost=False)
    hot = shells.queries.cgm(temperature_cuts=(1e5,)).phases[1]
    mass = timed("CGM hot mass", shells[hot.mass], gas, count=True)
    hot_rows = (radius < edges[-1]) & (np.asarray(gas["temp"]) >= 1e5)
    np.testing.assert_array_equal(mass.in_units("Msol"), np.histogram(radius[hot_rows], edges)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="Checkout to measure.")
    parser.add_argument("--particles", type=int, default=200_000, help="Particles per family.")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.repeats, args.particles) < 1:
        parser.error("repeats and particles must be positive")
    load_source(args.source, (), threads=1)
    print(f"{args.particles} particles per family, {args.repeats} repeats, 1 thread")
    run(args.particles, args.repeats)
