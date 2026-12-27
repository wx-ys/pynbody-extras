"""Cross-check the gas measurement graph on a spherical aperture around group zero."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray
from validate import blocks, published_model

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import (
    CGMProfile,
    ColumnDensity,
    GasSpecies,
    RadialMassFlux,
    RadialTransport,
    Sightline,
    SightlineAbsorption,
    SpeciesBudget,
)

EDGES = [0, 10, 25, 50, 100]
OXYGEN_G = 15.999 * 1.66053906660e-24
STRENGTH = 1e-13  # Illustrative integrated cross section in cm² km/s.


def aperture(folder, catalogue):
    """Geometric sample only. Use gas bulk velocity and minimum-image coordinates."""
    with h5py.File(catalogue) as file:
        centre = file["Group/GroupPos"][0].astype(float)
    columns = defaultdict(list)
    labels = {}
    for g, high in blocks(folder, centre=centre):
        pos = np.asarray(g["pos"])
        keep = high & (np.einsum("ij,ij->i", pos, pos) < EDGES[-1] ** 2)
        if keep.any():
            for key in ("pos", "vel", "mass", "rho", "u", "xe", "sfr", "elements", "neutral"):
                labels[key] = g[key].units
                columns[key].append(np.asarray(g[key])[keep])
    gas = pynbody.new(gas=sum(map(len, columns["mass"])))
    for key, pieces in columns.items():
        gas[key] = SimArray(np.concatenate(pieces), labels[key])
    mass = np.asarray(gas["mass"].in_units("g"))
    gas["vel"][:] -= np.average(np.asarray(gas["vel"]), weights=mass, axis=0)
    # One equal-volume radius per smoothing length. A numerical check
    # of the kernel integral, with no claim about the true cell shape.
    volume = mass / np.asarray(gas["rho"].in_units("g cm^-3"))
    gas["smooth"] = SimArray(np.cbrt(3 * volume / (4 * np.pi)) / units.kpc.in_units("cm"), "kpc")
    return gas


def measurement(table):
    model = published_model(table, shielded=False)
    stored = GasSpecies(("elements", 0), electron_abundance="xe")
    edges = np.linspace(-100, 100, 65).tolist()
    grid = Bin1D("x", edges=edges) @ Bin1D("y", edges=edges)
    ray = Sightline(
        [-100, 0, 0],
        [100, 0, 0],
        model.field("nOVI"),
        velocity_edges=np.linspace(-3000, 3000, 241).tolist(),
        thermal_broadening=True,
        temperature_field=model.field("temperature"),
        atomic_mass=OXYGEN_G,
    )
    plan = Pipeline(
        {
            "total": SpeciesBudget(model),
            "shells": SpeciesBudget(model, EDGES),
            "columns": ColumnDensity(grid, model.field("nOVI")),
            "cgm": CGMProfile(
                EDGES,
                electron_field=stored.field("ne"),
                hydrogen_field=model.field("nH"),
                temperature_field=model.field("temperature"),
            ),
            "transport": RadialTransport(EDGES, mass_field=model.field("mOVI")),
            "flux": RadialMassFlux(0, EDGES[-1], mass_field=model.field("mOVI")),
            "ray": ray,
            "line": SightlineAbsorption(source=ray, rest_wavelength=1031.93, integrated_cross_section=STRENGTH),
        }
    )
    replay = CalculatorBase.from_key(plan.signature_key)
    assert replay.signature_key == plan.signature_key
    return replay


def compare(gas, result):
    mass = float(result["total"]["mOVI"].in_units("g"))
    shells = result["shells"]["mOVI"]
    image = result["columns"]
    projected = (
        np.sum(np.asarray(image["column_density"]) * np.asarray(image["pixel_area"].in_units("cm^2"))) * OXYGEN_G
    )
    np.testing.assert_allclose(shells.in_units("g").sum(), mass, rtol=1e-11, atol=0)
    np.testing.assert_allclose(projected, mass, rtol=1e-11, atol=0)
    np.testing.assert_allclose(result["cgm"]["mass"].in_units("g").sum(), gas["mass"].in_units("g").sum(), rtol=1e-11)
    flux = np.average(np.asarray(result["transport"]["mass_flux"]).ravel(), weights=np.diff(EDGES))
    np.testing.assert_allclose(flux, result["flux"], rtol=1e-10, atol=0)
    ray = result["ray"]
    column = float(ray["column_density"])
    velocity_sum = float(ray["velocity_column"].sum())
    tau_integral = np.dot(result["line"]["optical_depth"], np.diff(ray["velocity_edges"]))
    np.testing.assert_allclose(tau_integral, STRENGTH * velocity_sum, rtol=1e-11, atol=0)
    return {
        "count": len(gas),
        "shell_edges_kpc": EDGES,
        "mOVI_Msol": float(shells.sum()),
        "shell_mOVI_Msol": np.asarray(shells).tolist(),
        "map_mass_relative_error": abs(projected / mass - 1),
        "net_OVI_flux_Msol_yr": float(flux),
        "sightline_intersections": len(ray["index"]),
        "sightline_OVI_cm2": column,
        "in_window_fraction": velocity_sum / column if column else None,
        "integrated_optical_depth_km_s": float(tau_integral),
    }


def compare_radiation(gas, thin, shielded):
    """Compare the same particles on the common domain of both fine grids."""
    a = published_model(thin, shielded=False)(gas)
    b = published_model(shielded, shielded=True)(gas)
    keep = a["valid"] & b["valid"]
    report = {"on_both_grids": int(keep.sum()), "excluded": int((~keep).sum())}
    stored = a["mH"].in_units("Msol") * np.asarray(gas["neutral"])
    sf = np.asarray(gas["sfr"]) > 0
    for name, subset in (("non_sf", ~sf), ("sf", sf)):
        use = keep & subset
        masses = {}
        for model, result in (("thin", a), ("shielded", b)):
            masses[model] = {k: float(result[k][use].in_units("Msol").sum()) for k in ("mNeutral", "mCIV", "mOVI")}
        report[name] = {"cells": int(use.sum()), "stored_neutral_Msol": float(stored[use].sum()), "Msol": masses}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="The same unshielded HM12 reference as in validate.py")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("catalogue", type=Path, help="The first matching group catalogue shard")
    parser.add_argument("--fine", type=Path, nargs=2, metavar=("THIN", "SHIELDED"), help="The two fine HM12 tables")
    args = parser.parse_args()
    sample = aperture(args.snapshot, args.catalogue)
    result = compare(sample, measurement(args.table)(sample))
    if args.fine:
        result["fine"] = compare_radiation(sample, *args.fine)
    print(json.dumps(result, indent=2))
