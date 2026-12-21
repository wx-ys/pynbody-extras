"""Save, refresh and reopen results for a snapshot, selection and halo.

Run `uv run --no-sync python examples/save_results.py` from this checkout.

Creates its own four-particle Tipsy snapshot and SQLite database in a temporary
output directory. No downloaded simulation data is required. The output remains
on disk so you can reopen the database and inspect its contents.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from _snapshot import write_snapshot
from pynbody.halo.number_array import HaloNumberCatalogue

import pynbodyext as pe
from pynbodyext.properties import ParamSum


def main() -> None:
    directory = Path(tempfile.mkdtemp(prefix="pynbody-database-quickstart-"))
    sim = write_snapshot(directory)
    total_mass = ParamSum("mass")

    # Calculate first; saving later creates the schema and records the input.
    result = total_mass.run(sim)
    with pe.Database(directory / "analysis.sqlite") as db:
        first_ref = result.save(db, name="total_mass")
        snap = db.snapshots["snapshot_099"]
        snapshot_key = snap.key
        np.testing.assert_allclose(snap.results["total_mass"].value.in_units("Msol"), 10.0)
        assert snap.results[total_mass].store_ref == first_ref
        assert snap.results[total_mass].calculator.to_signature().hash == total_mass.to_signature().hash

        # auto reuses the saved result; refresh produces a new pinned version.
        with db.use(mode="auto"):
            cached = total_mass.run(sim)
            assert cached.from_store and cached.store_ref == first_ref
            refreshed = total_mass.run(sim, mode="refresh")
            assert not refreshed.from_store and refreshed.store_ref != first_ref
            assert len(db.versions(first_ref)) == 2
        np.testing.assert_allclose(db.fetch(first_ref).value.in_units("Msol"), 10.0)

        # An exact particle selection preserves order and repeated indices.
        subset_result = total_mass.run(sim[[2, 0, 2]], database=db)
        selected = next(iter(snap.selections))
        selection_key = selected.key
        np.testing.assert_allclose(selected.load()["mass"].in_units("Msol"), [3.0, 1.0, 3.0])
        np.testing.assert_allclose(subset_result.value.in_units("Msol"), 7.0)

        # The qualified number-array adapter records this live catalogue on save.
        # 7 is the original halo ID, not the seventh row.
        sim["grp"] = np.array([7, 7, 12, -1])
        catalogue = HaloNumberCatalogue(sim, array="grp", ignore=-1)
        halo_result = total_mass.run(catalogue[7])
        halo_ref = halo_result.save(db, name="halo_mass")
        halo = snap.halos[7]
        np.testing.assert_allclose(halo.load()["mass"].in_units("Msol"), [1.0, 2.0])
        assert halo.results["halo_mass"].store_ref == halo_ref
        print(snap.results)
        print(snap.catalogues)

    # Reopen without the live sim/catalogue. Cached runs must not invoke a loader.
    del sim, catalogue
    with pe.Database(directory / "analysis.sqlite") as db:
        calls = []

        def unavailable_loader(path):
            calls.append(path)
            raise AssertionError("cache hit attempted to load particles")

        db.bind_loader("default", unavailable_loader)
        snap = db.snapshots[snapshot_key]
        assert total_mass.run(snap).store_ref == refreshed.store_ref
        assert total_mass.run(snap.selections[selection_key]).store_ref == subset_result.store_ref
        assert total_mass.run(snap.halos[7]).store_ref == halo_ref
        assert calls == []
        assert snap.results[total_mass].from_store
        np.testing.assert_allclose(db.fetch(first_ref).value.in_units("Msol"), 10.0)

    print("Validated: save, browse, refresh, history, subset replay, halo replay and zero-loader cache hits.")
    print(f"Output directory: {directory}")
    print(f"Database: {directory / 'analysis.sqlite'}")


if __name__ == "__main__":
    main()
