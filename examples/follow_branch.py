"""Trace a SubLink main branch through a missing catalogue.

Run `uv run --no-sync python examples/follow_branch.py` from this checkout.

Write two tiny snapshots and a three-node SubLink branch. The middle snapshot
has no registered catalogue. The output directory is left available for inspection.
"""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from _snapshot import write_snapshot
from pynbody.halo.number_array import HaloNumberCatalogue

import pynbodyext as pe
from pynbodyext.properties import ParamSum


def main() -> None:
    directory = Path(mkdtemp(prefix="pynbody-branch-"))
    columns = {
        "SubhaloID": [100, 101, 102],
        "SnapNum": [99, 97, 96],
        "SubfindID": [7, 8, 7],
        "DescendantID": [-1, 100, 101],
        "FirstProgenitorID": [101, 102, -1],
    }
    calculations = {"mass": ParamSum("mass").signature_key}
    with pe.Database(directory / "analysis.sqlite") as db:
        catalogues = {}
        for number, indices in [(99, [0, 1, 2]), (96, [0, 1])]:
            sim = write_snapshot(directory, number)
            sim["grp"] = np.zeros(len(sim), dtype=int)
            snap = db.register(sim, simulation="example", snapshot=str(number))
            cat = db.register_catalogue(snap, HaloNumberCatalogue(sim, array="grp"), name="groups")
            cat.halos[0].subhalos.register(7, particles=sim[indices])
            if number == 99:
                cat.halos[0].subhalos.register(8, particles=sim[[3]])
            catalogues[number] = cat

        tree = db.import_sublink(columns, name="example", revision="v1", root=(99, 7), catalogues=catalogues)
        study = tree.study(calculations=calculations)
        study.save(name="history")
        table = study.run()
        table.save(directory / "history.json")
        assert [cell.action for cell in study.plan()] == ["reuse", "reuse"]

        # Two pages of the same snapshot. Manual mode measures both objects
        # without consulting or overwriting the saved branch measurements.
        cat = catalogues[99]
        with db.particle_cache() as cache:
            batches = db.study_batches(objects=cat.subhalos, calculations=calculations, batch_size=1)
            for batch, expected in zip(batches, [6, 4], strict=True):
                page = batch.run(mode="manual")
                np.testing.assert_allclose(page.column("mass", units="Msol"), [expected])
            assert (cache.hits, cache.misses) == (1, 1)
            print(cache)

    history = pe.StudyTable.load(directory / "history.json").timeline
    masses = history.column("mass", units="Msol")
    assert masses.mask.tolist() == [False, True, False]
    np.testing.assert_allclose(masses.compressed(), [6, 3])
    print("SnapNum", history.snap_nums)
    print("Mass in Msol", masses)
    print("Gap at snapshot 97", history.cell((97, 8), "mass").reason)
    print("Saved study and table in", directory)


if __name__ == "__main__":
    main()
