"""Fit a triaxial test galaxy, save its potential and measure a small library of orbits."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import pynbody
from matplotlib.figure import Figure
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.properties import FrequencyMap, OrbitTrack, PotentialExpansion, PotentialModel, direct_field


def synthetic_galaxy() -> SimSnap:
    """Sample a flattened Plummer density with principal axes aligned to x, y and z."""
    rng = np.random.default_rng(37)
    n = 32768
    u = (np.arange(n) + 0.5) / n
    radius = 3 / np.sqrt(u ** (-2 / 3) - 1)
    direction = rng.standard_normal((n, 3))
    position = radius[:, None] * direction / np.linalg.norm(direction, axis=1, keepdims=True)
    sim = pynbody.new(dm=n)
    sim["pos"] = SimArray(position * [1.0, 0.84, 0.63], "kpc")
    sim["mass"] = SimArray(np.full(n, 5e10 / n), "Msol")
    return sim


def run(output: Path, *, check_direct: bool = False) -> tuple[OrbitTrack, FrequencyMap]:
    """Create a fresh output directory with the model, a table and a frequency map."""
    output.mkdir(parents=True)
    sim = synthetic_galaxy()
    fit = PotentialExpansion(2.7, basis="plummer", nmax=6, lmax=4, symmetry="triaxial")
    model = fit(sim)
    path = output / "model.npz"
    model.save(path)

    # Twenty-four test particles span both near-circular and eccentric initial conditions.
    r = np.linspace(1.6, 7.0, 24)
    q = np.column_stack((r, np.zeros_like(r), np.linspace(0.15, 1.1, len(r))))
    if check_direct:
        reference = direct_field(sim, softening=0.15, threads=2)
        _, force = reference(q)
        delta = np.linalg.norm(model.acceleration(q) - force, axis=1) / np.linalg.norm(force, axis=1)
        print(f"Median force difference against the softened sample {np.median(delta):.2%}")
    del sim, model

    field = PotentialModel.load(path)
    speed = np.sqrt(-r * np.asarray(field.acceleration(q))[:, 0])
    fraction = np.tile([0.32, 0.52, 0.75, 0.95], 6)
    v = np.column_stack((np.zeros_like(r), fraction * speed, 0.15 * speed))
    track = field.integrate(q, v, dt=1.0, steps=4096, method="yoshida4")
    result = track.frequency_map(n_terms=2, classify=True)
    print(f"Maximum relative energy error {np.max(track.max_relative_error):.3g}")
    print(f"Resolved all three axes for {np.isfinite(result.ratios).all(axis=1).sum()} of {len(r)} orbits")

    # Keep the same sampling times when testing integration error. A line
    # missing from either measurement also withholds the candidate label.
    refined = field.integrate(q, v, dt=0.5, steps=8192, stride=2, method="yoshida4")
    again = refined.frequency_map(n_terms=2, classify=True)
    comparison = again.compare(result)
    change = comparison["max_relative_change"]
    agree = comparison["agree"]
    family = comparison["family"]
    print(f"All three frequencies agree to 1% for {agree.sum()} of {len(r)} orbits at half the timestep")
    with (output / "lines.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "omega_x",
                "omega_y",
                "omega_z",
                "x_over_z",
                "y_over_z",
                "diffusion",
                "max_relative_error",
                "max_relative_frequency_change",
                "possible_line_switch",
                "possible_switch_on_repeat",
                "family_candidate",
            ]
        )
        for i in range(len(r)):
            writer.writerow(
                [
                    *np.asarray(result.omega[i]),
                    *result.ratios[i],
                    result.diffusion[i],
                    track.max_relative_error[i],
                    change[i],
                    result.possible_line_switch[i].any(),
                    comparison["possible_line_switch"][i].any(),
                    family[i],
                ]
            )
    figure = Figure(figsize=(6.4, 4.6), layout="constrained")
    ax = figure.subplots()
    points = result.plot(ax, cmap="viridis", s=34)
    figure.colorbar(points, ax=ax, label="log₁₀ fractional frequency drift")
    ax.set_title("Test-particle frequencies in a triaxial potential")
    figure.savefig(output / "map.png", dpi=150)
    return track, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for model.npz, lines.csv and map.png")
    parser.add_argument("--direct", action="store_true", help="Also compare initial forces by direct summation")
    args = parser.parse_args()
    target = args.output or Path(tempfile.mkdtemp()) / "orbits"
    run(target, check_direct=args.direct)
    print("Results saved in", target.resolve())
