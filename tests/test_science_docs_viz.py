"""Run the public visualization examples with physical arrays and a headless canvas."""

import doctest
import inspect
import re
from contextlib import ExitStack

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz

NAMES = """
Surface first_surface Explorer CameraLink explore link replay hdr_rgb particle_preview
surface_rgb Bivariate bivariate SpatialIndex Scene XRayMaps xray_maps Panel PanelGrid
RayLink panels partition LeafVolume TransferProfile transfer_profile TileWindow
TileBrowser GalaxyTrack TileProgress read_tiles write_tiles MeshSlice prepare_mesh
write_grid interpolate resample RayProfile mesh_slice mesh_slices ray_profile scene
observe_timeline image grid load HDF5Storage
""".split()


@pytest.fixture
def example_inputs(tmp_path, name):
    existing = set(plt.get_fignums())
    rho = np.broadcast_to([1.0, 3.0], (3, 2, 2))
    volume = viz.grid({"rho": rho}, edges=(np.arange(4), np.arange(3), np.arange(3)), units={"rho": "Msol kpc^-3"})
    cam = viz.Camera((1.5, 1, 1), (0, 0, 1), (3, 2), 2, (3, 2))
    request = viz.view(cam).integral("rho", name="column").mean("rho", name="mean")
    mesh = viz.VoronoiData.from_fields(
        np.random.default_rng(758).random((9, 3)) * 2,
        boxsize=2,
        temp=SimArray(np.full(9, 40.0), "K"),
        mass=SimArray(np.arange(9.0), "Msol"),
    )
    inputs = {"tmp_path": tmp_path, "volume": volume, "cam": cam, "request": request, "mesh": mesh}
    try:
        with ExitStack() as cleanup:
            if name == "load":
                from test_database import write_snapshot

                from pynbodyext import Database
                from pynbodyext.calculate import Bin1D, Bin3D

                db = cleanup.enter_context(Database(tmp_path / "viz.sqlite"))
                sim = write_snapshot(tmp_path / "particles")
                bins = Bin3D(*(Bin1D(axis, 0, 12, n) for axis, n in zip("xyz", (3, 2, 4), strict=True)))
                plan = bins[bins.queries.deposit("mass", method="cic").density].volume
                inputs.update(db=db, ref=plan.run(sim).save(db))
            if name == "GalaxyTrack":
                from test_sublink import columns

                from pynbodyext.sublink import SubLinkTree

                inputs["tree"] = SubLinkTree.read(columns())
            if name == "LeafVolume":
                import pynbody

                from pynbodyext.properties import LeafGrid

                gas = pynbody.new(gas=1)
                gas["pos"] = SimArray([[0.2, 0.2, 0.2]], "kpc")
                gas["mass"] = SimArray([1.0], "Msol")
                tree = LeafGrid([0] * 3, [3] * 3, min_depth=1, max_depth=1)(gas)
                tree["rho"] = SimArray(np.ones(len(tree["volume"])), "Msol kpc^-3")
                inputs["tree"] = tree
            if name in {"TileWindow", "TileBrowser", "read_tiles"}:
                inputs["path"] = tmp_path / "columns.h5"
                viz.write_tiles(inputs["path"], volume, request)
            if name in {"XRayMaps", "xray_maps"}:
                from pynbodyext.properties import xray_band_table

                inputs["table"] = xray_band_table(
                    [1e5, 1e7], [0.5, 1, 2], np.full((2, 2), 1e-23), bands={"soft": (0.5, 1)}
                )
            yield inputs
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


@pytest.mark.parametrize("name", NAMES)
def test_visual_science_example(name, example_inputs):
    obj = getattr(viz, name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    intro, *parts = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(parts[::2], parts[1::2], strict=True))
    assert intro.splitlines()[0].endswith(".")
    assert {"See Also", "Notes", "Examples"} <= sections.keys()
    assert {"Returns", "Yields", "Attributes"} & sections.keys()
    fields = sections.get("Parameters", sections.get("Attributes", ""))
    params = re.findall(r"^\**(\w+) : .+\n    \S", fields, re.MULTILINE)
    assert set(params) == set(inspect.signature(obj).parameters)
    sample = doctest.DocTestParser().get_doctest(doc, example_inputs, name, inspect.getfile(obj), 0)
    assert "import " in sections["Examples"] and "assert " in sections["Examples"]
    result = doctest.DocTestRunner().run(sample)
    assert result.failed == 0 and result.attempted == len(sample.examples) > 0
