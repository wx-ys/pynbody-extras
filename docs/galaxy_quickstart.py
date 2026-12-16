"""Compare two small simulations with different snapshot numbers.

Run `uv run --no-sync python docs/galaxy_quickstart.py` from this checkout.
The four-particle snapshots, databases and tree plot stay in the printed
temporary directory. All redshifts and memberships here are illustrative.
"""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from database_quickstart import write_snapshot
from matplotlib.figure import Figure
from pynbody.halo.number_array import HaloNumberCatalogue

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Pipeline
from pynbodyext.plot.image import ImageData
from pynbodyext.plot.merger_tree import plot_merger_tree
from pynbodyext.properties import InertiaTensor, ParamSum, PrincipalAxes
from pynbodyext.transforms import ShiftPosTo


def history(directory: Path, simulation: str, snaps: tuple[int, int, int]) -> StudyTable:
    final, middle, early = snaps
    links = {
        "SnapNum": [final, middle, early, middle],
        "SubfindID": [7, 7, 7, 8],
        "SubhaloID": [50, 64, 93, 81],
        "DescendantID": [-1, 50, 64, 50],
        "FirstProgenitorID": [64, 93, -1, -1],
        "NextProgenitorID": [-1, 81, -1, -1],
    }
    mass = {"M": ParamSum("mass")}
    with Database(directory / f"{simulation}.sqlite") as db:
        catalogues = {}
        for number in snaps:
            sim = write_snapshot(directory, number)
            sim["grp"] = np.zeros(len(sim), dtype=int)
            snap = db.register(sim, simulation=simulation, snapshot=str(number))
            cat = db.register_catalogue(snap, HaloNumberCatalogue(sim, array="grp"), name="groups")
            host = cat.halos[0]
            host.subhalos.register(7, particles=sim[:3] if number == final else sim[:2])
            if number == middle:
                host.subhalos.register(8, particles=sim[2:])
                pages = db.study_batches(objects=cat.subhalos, calculations=mass, batch_size=8, max_particles=3)
                # Two objects with two particles each require separate batches.
                with db.particle_cache():
                    totals = [page.run().column("M", units="Msol")[0] for page in pages]
                np.testing.assert_allclose(totals, [3, 7])
            catalogues[number] = cat

        tree = db.import_sublink(links, name="galaxy", revision="1", root=(final, 7), catalogues=catalogues)
        figure = Figure(figsize=(5, 3), layout="constrained")
        plot_merger_tree(tree, labels=True, ax=figure.subplots())
        figure.savefig(directory / f"{simulation}.png")
        result = tree.study(calculations=mass).run()
        result.save(directory / f"history-{simulation}.json")
        return result


def main() -> None:
    directory = Path(mkdtemp(prefix="galaxy-comparison-"))
    a = history(directory, "A", (99, 98, 96))
    b = history(directory, "B", (80, 77, 75))
    comparison = a.align_redshift(
        b, redshifts={99: 0, 98: 0.04, 96: 0.5}, other_redshifts={80: 0, 77: 0.2, 75: 0.4}, max_delta_z=0.05
    )
    first, second = comparison.columns("M", units="Msol")
    np.testing.assert_allclose(first, [6, 3, 3])
    np.testing.assert_allclose(second.compressed(), [6, 6])
    assert comparison.cells("M")[-1][1].reason == "outside_tolerance"
    print("Paired masses in Msol", first, second)

    # Use one reversible frame for both outputs.
    sim = write_snapshot(directory, 42)
    original = sim["pos"].copy()
    centre = np.average(np.asarray(original), axis=0, weights=np.asarray(sim["mass"]))
    tensor = InertiaTensor()
    shape = Pipeline({"I": tensor, "frame": PrincipalAxes(source=tensor)}).transform(ShiftPosTo(centre))
    result = shape(sim)
    moments, axes = result["frame"]
    np.testing.assert_allclose(axes @ np.diag(moments) @ axes.T, result["I"], atol=1e-10)
    np.testing.assert_allclose(sim["pos"], original)
    print("Principal moments", moments, moments.units)

    # The two bright pixels account for 1/4 and 3/4 of the total flux.
    image = ImageData(np.array([[1, 0], [0, 3]]))
    morphology = image.process.morphology
    np.testing.assert_allclose([morphology.gini(), morphology.m20()], [5 / 6, np.log10(0.25)])
    print("Gini and M20", morphology.gini(), morphology.m20())
    print("Output directory", directory)


if __name__ == "__main__":
    main()
