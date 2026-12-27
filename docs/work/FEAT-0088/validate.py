"""Reproduce optional equilibrium validation with explicitly supplied local data."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.properties import (
    GasSpecies,
    HydrogenPartition,
    IonizationEquilibrium,
    interpolate_ionization,
    ionization_table,
    iter_hdf5_particles,
    load_ionization_table,
)

FIELDS = ("HI", "HII", "CIV", "OVI")
CHANNELS = (("H", 0), ("H", 1), ("C", 3), ("O", 5))


def _catalogue(path, name):
    """Read the full tab-separated electronic tables with column metadata."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not any("J/ApJS/168/213/" + name in s for s in lines if s.startswith("#Name:")):
        raise ValueError(f"Expected the equilibrium catalogue {name}.")
    rows = [s for s in lines if s.strip() and not s.startswith("#")]
    columns = rows[0].split()
    values = np.loadtxt(rows[3:])
    return dict(zip(columns, values.T, strict=True))


def collisional_grid(ions, rates):
    """Validate fractions and rates independently of the photoionized grids."""
    raw = _catalogue(ions, "ion_CIE")
    cooling = _catalogue(rates, "cef_CIE")
    t = raw["T"]
    ct = cooling["T"]
    for axis in (t, ct):
        if axis.shape != (201,) or axis[0] != 1e4 or axis[-1] != 1e8:
            raise ValueError("Expected the complete published CIE temperature grid.")
    scales = ("1e-3", "1e-2", "1e-1", "1", "2")
    z = np.array(scales, float)
    loss = np.column_stack([cooling[f"Lambda(Z={s})"] for s in scales])
    # Gnat & Sternberg (2007), Table 1, number abundances relative to H.
    metals = {
        "C": 2.45e-4,
        "N": 6.03e-5,
        "O": 4.57e-4,
        "Ne": 1.95e-4,
        "Mg": 3.39e-5,
        "Si": 3.24e-5,
        "S": 1.38e-5,
        "Fe": 2.82e-5,
    }
    fractions = {}
    xe = np.zeros_like(loss)
    for element, abundance in {"H": 1, "He": 1 / 12, **metals}.items():
        stages = np.column_stack([v for k, v in raw.items() if k.endswith("/" + element)])
        # The catalogue rounds all stages to two significant figures.
        stages /= stages.sum(axis=1, keepdims=True)
        fractions[element] = stages
        charge = stages @ np.arange(stages.shape[1])
        xe += charge[:, None] * abundance * (z if element in metals else 1)
    values = {
        name: np.broadcast_to(fractions[k][:, j, None], loss.shape)
        for name, (k, j) in zip(FIELDS, CHANNELS, strict=True)
    }
    ion_grid = ionization_table(
        {"log_T": np.log10(t), "log_Z": np.log10(z)},
        dict(values, electron_abundance=xe),
        source="Gnat & Sternberg (2007), Tables 1 and 2a, rounded budgets closed per element",
        equilibrium="CIE",
    )
    # The two printed temperature axes differ at a few rounded knots.
    # Preserve both grids. Only the electron count needs resampling.
    fractions_at_nodes = interpolate_ionization(ion_grid, T=t[:, None], Z=z)
    for key, v in values.items():
        np.testing.assert_allclose(fractions_at_nodes[key], v, atol=1e-15, rtol=1e-12)
    electrons = interpolate_ionization(ion_grid, T=ct[:, None], Z=z)["electron_abundance"]
    independent = np.column_stack([np.interp(np.log10(ct), np.log10(t), col) for col in xe.T])
    np.testing.assert_allclose(electrons, independent, rtol=1e-13)
    table = ionization_table(
        {"log_T": np.log10(ct), "log_Z": np.log10(z)},
        {"electron_abundance": electrons, "cooling": np.log10(loss), "heating": np.zeros_like(loss)},
        source="Gnat & Sternberg (2007), Tables 1–3, charge sum at cooling knots",
        equilibrium="CIE",
        rate_basis="ne_nH",
        log_fields=("cooling",),
    )
    gas = pynbody.new(gas=loss.size)
    gas["rho"] = SimArray(np.geomspace(1e-30, 1e-22, loss.size), "g cm^-3")
    gas["temp"] = SimArray(np.repeat(ct, len(z)), "K")
    gas["Z"] = np.tile(z, len(t)) * 0.0134
    calc = IonizationEquilibrium(0.7, table=table, metallicity="Z", mass_field=None)
    sample = calc(gas)
    expected = loss.ravel() * independent.ravel() * (np.asarray(sample["nH"]) ** 2) / np.asarray(gas["rho"])
    np.testing.assert_allclose(sample["cooling_rate"], expected, rtol=1e-12, atol=0)
    gas["temp"][:] = np.repeat(t, len(z))
    pure = np.asarray(IonizationEquilibrium(0.7, mass_field=None)(gas)["fHI"])[:: len(z)]
    good = fractions["H"][:, 0] > 0
    diff = np.log10(pure[good] / fractions["H"][good, 0])
    return table, {
        "knots": loss.size,
        "different_temperatures": int((ct != t).sum()),
        "max_relative_error": float(np.max(np.abs(np.asarray(sample["cooling_rate"]) / expected - 1))),
        "pure_h_nodes": int(good.sum()),
        "pure_h_signed_dex": float(np.median(diff)),
        "pure_h_abs_dex": _percentiles(np.abs(diff)),
        "solar_peak_T": ct[loss[:, 3].argmax()],
        "solar_peak_Lambda": loss[:, 3].max(),
        "oxygen_peak_T": t[raw["O5+/O"].argmax()],
    }


def _reference(path, samples):
    """Form the eight trilinear corner terms directly in the original file order."""
    with h5py.File(path) as file:
        axes = [file["O"].attrs[k].astype(float) for k in ("Parameter1", "Parameter2", "Temperature")]
        grids = [file[k][i].astype(float) for k, i in CHANNELS]
    low = [np.searchsorted(a, v).clip(1, len(a) - 1) - 1 for a, v in zip(axes, samples, strict=True)]
    t = [(v - a[j]) / (a[j + 1] - a[j]) for a, v, j in zip(axes, samples, low, strict=True)]
    reference = np.zeros((len(grids), len(samples[0])))
    for di, dj, dk in product([0, 1], repeat=3):
        w = (t[0] if di else 1 - t[0]) * (t[1] if dj else 1 - t[1]) * (t[2] if dk else 1 - t[2])
        for j, array in enumerate(grids):
            reference[j] += w * array[low[0] + di, low[1] + dj, low[2] + dk]
    linear = 10**reference
    closure = np.abs(linear[:2].sum(axis=0) - 1)
    linear[:2] /= linear[:2].sum(axis=0)
    return linear, closure


def _percentiles(values):
    return np.percentile(values, [50, 90, 99]).tolist() if values.size else []


def interpolation_checks(path, background, q, ovi):
    """Test charge closure and withhold genuine knots when comparing interpolants."""
    stages = tuple("OI OII OIII OIV OV OVI OVII OVIII OIX".split())
    oxygen = load_ionization_table(
        path, format="hummels17", fields=stages, background=background, shielded="_ss_" in path.name
    )
    sampled = interpolate_ionization(oxygen, **q)
    np.testing.assert_allclose(sampled["OVI"], ovi, atol=0, rtol=1e-13)
    closure = np.abs(sum(sampled[k] for k in stages) - 1)
    report = {
        "oxygen_closure": _percentiles(closure),
        "oxygen_closure_mean": float(np.mean(closure)),
        "oxygen_closure_max": float(np.max(closure)),
    }
    with h5py.File(path) as file:
        grid = dict(oxygen["axes"])
        z = grid["z"][grid["z"] <= 5]
        if not len(z) or z[0] != 0:
            raise ValueError("The withheld-knot comparison requires a z=0 plane.")
        axes = {"log_nH": grid["log_nH"][::2], "z": z, "log_T": grid["log_T"][::2]}
        # Keep even indices for the fit and evaluate odd indices on both axes.
        # The last knot on an even-length axis has no right bracket.
        inside = slice(1, -1, 2)
        query = {
            "nH": 10 ** grid["log_nH"][inside, None, None],
            "T": 10 ** grid["log_T"][None, None, inside],
            "z": z[None, :, None],
        }
        raw = {
            name: file[k][i, :, : len(z), :].astype(float)
            for name, (k, i) in zip(FIELDS[2:], CHANNELS[2:], strict=True)
        }
    report["redshifts"] = z.tolist()
    for kind in ("linear", "log", "asinh"):
        knots = {k: col[::2, :, ::2] for k, col in raw.items()}
        coarse = ionization_table(
            axes,
            {k: 10**col for k, col in knots.items()} if kind == "linear" else knots,
            source="Decimated density and temperature knots of " + path.name,
            equilibrium="PIE",
            background=background,
            shielded="_ss_" in path.name,
            log_fields=() if kind == "linear" else tuple(knots),
            asinh_scale=1e-7 if kind == "asinh" else None,
        )
        data = interpolate_ionization(coarse, **query)
        for name, column in raw.items():
            truth = column[inside, :, inside]
            trace = (truth > -12) & (truth <= -6)
            for group, mask in (
                ("z0", (truth > -6) & (query["z"] == 0)),
                ("higher", (truth > -6) & (query["z"] > 0)),
                ("trace", trace & (query["z"] > 0)),
            ):
                residual = np.log10(data[name][mask]) - truth[mask]
                report[f"{group}_{kind}_{name}"] = {"n": int(mask.sum()), "abs_dex": _percentiles(np.abs(residual))}
    return report


def sample_file(path, background, samples):
    start = perf_counter()
    table = load_ionization_table(
        path, format="hummels17", background=background, shielded="_ss_" in path.name, fields=FIELDS
    )
    cold = perf_counter() - start
    q = {"nH": 10 ** samples[0], "z": samples[1], "T": 10 ** samples[2]}
    times, separate = [], []
    for _ in range(5):
        start = perf_counter()
        result = interpolate_ionization(table, **q)
        times.append(perf_counter() - start)
    for channel in FIELDS:
        alone = load_ionization_table(
            path, format="hummels17", background=background, shielded="_ss_" in path.name, fields=[channel]
        )
        durations = []
        for _ in range(5):
            start = perf_counter()
            interpolate_ionization(alone, **q)
            durations.append(perf_counter() - start)
        separate.append(np.median(durations))
    fractions = np.stack([result[name] for name in FIELDS])
    independent, closure = _reference(path, samples)
    np.testing.assert_allclose(fractions, independent, atol=0, rtol=2e-12)
    return fractions, {
        "sha256": table["sha256"],
        "shape": [len(axis) for _, axis in table["axes"]],
        "load_seconds": cold,
        "median_seconds": float(np.median(times)),
        "separate_seconds": float(sum(separate)),
        "max_relative_error": float(np.max(np.abs(fractions / independent - 1))),
        "raw_H_closure": _percentiles(closure),
        "checks": interpolation_checks(path, background, q, fractions[-1]),
    }


def compare_tables(paths, count):
    rng = np.random.default_rng(705)
    samples = (rng.uniform(-8, 2, count), rng.uniform(0, 5, count), rng.uniform(3, 8, count))
    baseline = None
    records = {}
    for path in paths:
        background = "FG09" if path.name.startswith("fg2009") else "HM12"
        fractions, record = sample_file(path, background, samples)
        if baseline is None:
            baseline = fractions
        else:
            for key, before, after in zip(FIELDS, baseline, fractions, strict=True):
                keep = (before > 1e-6) & (after > 1e-6)
                record[key] = {
                    "n": int(keep.sum()),
                    "abs_dex": _percentiles(np.abs(np.log10(after[keep] / before[keep]))),
                }
        records[path.name] = record
    return records


def blocks(folder, *, centre=None):
    """Use each shard's declared cgs factors and cosmological exponents."""
    datasets = {
        "rho": "Density",
        "u": "InternalEnergy",
        "mass": "Masses",
        "sfr": "StarFormationRate",
        "xe": "ElectronAbundance",
        "neutral": "NeutralHydrogenAbundance",
        "Z": "GFM_Metallicity",
        "high": "HighResGasMass",
        "elements": "GFM_Metals",
        "net": "GFM_CoolingRate",
    }
    if centre is not None:
        datasets.update(pos="Coordinates", vel="Velocities")
    datasets = {k: "PartType0/" + v for k, v in datasets.items()}
    paths = sorted(folder.glob("*.hdf5"))
    if not paths:
        raise ValueError("No snapshot shards.")
    for path in paths:
        with h5py.File(path) as file:
            header = file["Header"].attrs
            if abs(header["Redshift"]) > 1e-8 or header["NumFilesPerSnapshot"] != len(paths):
                raise ValueError("Expected all shards of a redshift-zero snapshot.")
            scales = {}
            if centre is not None:
                box = header["BoxSize"]
            for key in datasets.keys() & {"rho", "u", "mass", "sfr", "pos", "vel"}:
                attrs = file[datasets[key]].attrs
                scales[key] = (
                    attrs["to_cgs"] * header["Time"] ** attrs["a_scaling"] * header["HubbleParam"] ** attrs["h_scaling"]
                )
        for raw in iter_hdf5_particles(path, datasets, field_units=dict.fromkeys(datasets, "1"), chunk_size=100000):
            high = np.asarray(raw.pop("high")) > 0.9 * np.asarray(raw["mass"])
            gas = pynbody.new(gas=len(high))
            if centre is not None:
                pos = np.asarray(raw.pop("pos"), dtype=float) - centre
                pos -= box * np.rint(pos / box)
                gas["pos"].units, gas["vel"].units = "kpc", "km s^-1"
                gas["pos"][:] = pos * scales["pos"] / units.kpc.in_units("cm")
                gas["vel"][:] = np.asarray(raw.pop("vel"), dtype=float) * scales["vel"] * 1e-5
            for key, arr in raw.items():
                unit = {"rho": "g cm^-3", "u": "erg g^-1", "mass": "g", "sfr": "g s^-1", "net": "erg cm^3 s^-1"}.get(
                    key, "1"
                )
                gas[key] = SimArray(np.asarray(arr, dtype=float) * scales.get(key, 1), unit)
            yield gas, high


def _thermal_inputs():
    return {
        "hydrogen_fraction": ("elements", 0),
        "redshift": 0,
        "temperature_field": None,
        "thermal_field": "u",
        "electron_abundance": "xe",
        "star_forming_field": "sfr",
        "eos_temperature": 1e4,
    }


def published_model(path, *, shielded):
    table = load_ionization_table(
        path, format="hummels17", background="HM12", shielded=shielded, fields=FIELDS, redshift=0
    )
    return IonizationEquilibrium(
        **_thermal_inputs(), table=table, elements={"C": ("elements", 2), "O": ("elements", 4)}, bounds="nan"
    )


def _models(path, cie):
    opts = _thermal_inputs()
    models = {
        "thin": IonizationEquilibrium(**opts, background="HM01"),
        "shielded": IonizationEquilibrium(**opts, background="HM01", shielding="rahmati13_z0"),
        "table": published_model(path, shielded=False),
    }
    cooling = None
    if cie is not None:
        thermal = {k: v for k, v in opts.items() if k != "redshift"}
        cooling = IonizationEquilibrium(**thermal, table=cie, metallicity="Z", bounds="nan", mass_field=None)
    stored = HydrogenPartition(
        "neutral", hydrogen_fraction=("elements", 0), molecular="gk11", length=100, radiation=1.0, metallicity="Z"
    )
    alternatives = {
        name: HydrogenPartition(
            "neutral", hydrogen_fraction=("elements", 0), molecular=name, radiation=1, metallicity="Z", **args
        )
        for name, args in (("gd14", {"length": 100, "resolution": 100}), ("polzin24", {}))
    }
    # The last case deliberately retains the effective equation-of-state
    # energy for a sensitivity test only. It is not a kinetic temperature.
    sf_models = {
        name: IonizationEquilibrium(
            **{**opts, "eos_temperature": temp, "star_forming_field": marker},
            background="HM01",
            shielding="rahmati13_z0",
        )
        for name, temp, marker in (("cold", 1e3, "sfr"), ("effective", None, None))
    }
    return models, stored, alternatives, sf_models, cooling


def _compare_rates(gas, sf, cooling, observed, count, residuals):
    calc = cooling(gas)
    hot = ~sf & (np.asarray(calc["temperature"]) >= 1e5)
    use = hot & calc["valid"]
    positive = use & (observed > 0)
    count["hot"] += int(hot.sum())
    count["hot_on_grid"] += int(use.sum())
    count["hot_low_Z"] += int(np.sum(hot & (np.asarray(gas["Z"]) < 1e-3 * 0.0134)))
    count["hot_net_loss"] += int(positive.sum())
    ratio = np.asarray(calc["cooling_rate"])[positive] / observed[positive]
    residuals["cie_hot"].append(np.log10(ratio).astype(np.float32))


def _compare_ions(gas, sf, mh, models, count, sums, residuals, cooling_time):
    ref = np.asarray(gas["neutral"])
    for name, model in models.items():
        data = model(gas)
        fraction = np.asarray(data["fNeutral"])
        valid = data["valid"]
        count[name + "_outside"] += int((~valid).sum())
        np.testing.assert_allclose(data["fHI"][valid] + data["fHII"][valid], 1, rtol=1e-14)
        if name == "shielded":
            # A timescale comparison at a fixed state, with no parcel history.
            loss = ~sf & np.isfinite(cooling_time) & (cooling_time > 0)
            tau = np.asarray(data["hydrogen_relaxation_time"].in_units("Gyr"))
            ratio = tau[loss] / cooling_time[loss]
            count["non_sf_net_loss"] += int(loss.sum())
            count["relaxation_at_least_cooling"] += int(np.sum(ratio >= 1))
            residuals["relaxation_over_cooling"].append(np.log10(ratio).astype(np.float32))
        for group, mask in (("sf", sf), ("non_sf", ~sf)):
            use = mask & valid
            k = name + "_" + group
            count[k] += int(use.sum())
            sums[k] += float(np.sum(mh[use] * fraction[use]))
            sums[k + "_ref"] += float(np.sum(mh[use] * ref[use]))
            positive = use & (ref > 0) & (fraction > 0)
            residuals[k].append(np.log10(fraction[positive] / ref[positive]).astype(np.float32))
            if name == "shielded":
                xe = np.asarray(gas["xe"])
                predicted = np.asarray(data["electron_abundance"])
                keep = use & (xe > 0) & (predicted > 0)
                residuals["electron_" + group].append(np.log10(predicted[keep] / xe[keep]).astype(np.float32))
        if name == "table":
            for key in ("mCIV", "mOVI"):
                sums[key] += float(data[key][valid].sum())


def compare_snapshot(folder, path, limit, cie):
    """Compare high-resolution gas without tuning any model to the stored fractions."""
    models, stored, alternatives, sf_models, cooling = _models(path, cie)
    net = GasSpecies(
        ("elements", 0), cooling_field="net", positive="heating", cooling_basis="nH_squared", thermal_field="u"
    )
    count = defaultdict(int)
    sums = defaultdict(float)
    residuals = defaultdict(list)
    max_error = 0.0
    for i, (g, high) in enumerate(blocks(folder)):
        if limit and i >= limit:
            break
        count["total"] += len(g)
        count["high"] += int(high.sum())
        if not high.any():
            continue
        gas = g[high]
        sf = np.asarray(gas["sfr"]) > 0
        count["sf"] += int(sf.sum())
        ref = np.asarray(gas["neutral"])
        part = stored(gas)
        mh = np.asarray(part["mH"])
        for key in ("mH", "mHI", "mHII", "mH2", "mNeutral"):
            sums["stored_" + key] += float(part[key].sum())
        error = np.asarray(part["nHI"] + part["nHII"] + 2 * part["nH2"]) / np.asarray(part["nH"]) - 1
        max_error = max(max_error, float(np.max(np.abs(error))))
        np.testing.assert_allclose(part["mNeutral"], mh * ref, rtol=2e-14)
        del part
        for key, partition in alternatives.items():
            other = partition(gas)
            np.testing.assert_allclose(other["mHI"] + other["mH2"], mh * ref, rtol=2e-14)
            sums[key + "_mH2"] += float(other["mH2"].sum())
            del other
        if sf.any():
            for key, alternative in sf_models.items():
                sums[key + "_sf"] += float(alternative(gas[sf])["mNeutral"].sum())
        rates = net(gas)
        if cooling is not None:
            _compare_rates(gas, sf, cooling, np.asarray(rates["cooling_rate"]), count, residuals)
        _compare_ions(gas, sf, mh, models, count, sums, residuals, np.asarray(rates["cooling_time"].in_units("Gyr")))
    stats = {}
    for key, values in residuals.items():
        dex = np.concatenate(values)
        if len(dex):
            stats[key] = {
                "n_positive": len(dex),
                "signed": float(np.median(dex)),
                "absolute": _percentiles(np.abs(dex)),
            }
            if key + "_ref" in sums and sums[key + "_ref"] > 0:
                stats[key]["mass_ratio"] = sums[key] / sums[key + "_ref"]
    return {"count": count, "mass_Msol": sums, "max_relative_nuclei_error": max_error, "log10_ratio": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+", help="Original filenames, unshielded HM12 reference first")
    parser.add_argument("--count", type=int, default=200000)
    parser.add_argument("--snapshot", type=Path, action="append", default=[])
    parser.add_argument(
        "--cie",
        type=Path,
        nargs=2,
        metavar=("IONS", "COOLING"),
        help="Tab-separated equilibrium tables ion_CIE and cef_CIE",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum chunks per snapshot")
    args = parser.parse_args()
    result = {"tables": compare_tables(args.tables, args.count), "snapshots": {}}
    cie = None
    if args.cie:
        cie, result["cie"] = collisional_grid(*args.cie)
    for folder in args.snapshot:
        result["snapshots"][folder.name] = compare_snapshot(folder, args.tables[0], args.limit, cie)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
