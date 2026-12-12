"""Exercise lazy, family-specific fields through the installed Gadget HDF reader."""

from pathlib import Path

import h5py
import numpy as np
import pynbody

import pynbodyext as pe


def write_gadget(path):
    counts = np.array([4, 2, 0, 0, 3, 0], dtype="u4")
    length, mass, velocity = 3.08567758e21, 1.98847e43, 1e5
    # Unit description, CGS factor and powers of a and h.
    scales = {
        "Coordinates": ("U_L", length, 1, -1),
        "Velocities": ("U_V", velocity, 0.5, 0),
        "Masses": ("U_M", mass, 0, -1),
        "Density": ("[U_M U_L^-3]", mass / length**3, -3, 2),
        "InternalEnergy": ("[U_V^2]", velocity**2, 0, 0),
    }
    with h5py.File(path, "w") as file:
        file.create_group("Header").attrs.update(
            NumPart_ThisFile=counts,
            NumPart_Total=counts,
            NumFilesPerSnapshot=1,
            MassTable=np.zeros(6),
            Time=0.5,
            Redshift=1.0,
            BoxSize=72.0,
            HubbleParam=0.7,
            Omega0=0.3,
            OmegaLambda=0.7,
        )
        file.create_group("Units").attrs.update(
            UnitLength_in_cm=length,
            UnitMass_in_g=mass,
            UnitVelocity_in_cm_per_s=velocity,
            UnitTime_in_s=length / velocity,
        )
        for kind in (0, 1, 4):
            group = file.create_group(f"PartType{kind}")
            ids = np.arange(int(counts[kind])) + 10 * kind + 1
            group["ParticleIDs"] = ids
            group["Masses"] = ids.astype(float)
            group["Coordinates"] = ids[:, None] + np.arange(3.0)
            group["Velocities"] = group["Coordinates"][()] / 4
            if kind == 0:
                group["Density"] = 0.2 * ids
                group["InternalEnergy"] = 0.1 * ids
            if kind == 4:
                group["StellarFormationTime"] = 0.01 * ids
                group["Metallicity"] = 0.001 * ids
            for key, dataset in group.items():
                unit, factor, a, h = scales.get(key, ("dimensionless", 1.0, 0, 0))
                dataset.attrs.update(VarDescription=unit, CGSConversionFactor=factor)
                dataset.attrs["aexp-scale-exponent"] = a
                dataset.attrs["h-scale-exponent"] = h


def test_cached_gadget_preserves_lazy_family_fields_and_units(tmp_path):
    path = tmp_path / "snapshot_099.hdf5"
    write_gadget(path)
    native = pynbody.load(path)
    native.physical_units()
    fields = [
        ("gas", "rho"),
        ("gas", "u"),
        ("star", "metals"),
        ("star", "aform"),
        ("gas", "mass"),
        (None, "mass"),
        (None, "pos"),
        (None, "vel"),
    ]
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(native, simulation="box", snapshot="99")
        db.bind_loader("default", lambda uri: pynbody.load(Path(uri)))
        with db.particle_cache() as cache:
            for order in (fields, reversed(fields), fields):
                loaded = obj.load()
                assert loaded.filename == path and not loaded.partial_load
                for family, key in order:
                    expected = (getattr(native, family) if family else native)[key]
                    actual = (getattr(loaded, family) if family else loaded)[key]
                    assert actual.units == expected.units
                    np.testing.assert_allclose(actual, expected)
                loaded.gas["rho"][:] = -1
                loaded.star["metals"][:] = -1
                loaded["mass"][:] = -1
            assert (cache.hits, cache.misses) == (2, 1)
