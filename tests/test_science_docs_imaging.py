"""Exercise detached imaging and plotting examples on deterministic small inputs."""

import doctest
import inspect
import re
from importlib import import_module

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.image import OPERATIONS, ImageData
from pynbodyext.imaging.volume import Camera, VoronoiVolume

GROUPS = """
plot.image.display DisplayOps draw_contour draw_image draw_imshow draw_pcolormesh
imaging.image.smooth value_limits SmoothOps stretch_functions
imaging.image AdaptiveMap ImageData as_image add_noise add_poisson_noise ImageDataView ImageOp ImageOps convolve_psf deconvolve_psf gaussian_psf normalize_psf RGBImage box_smooth downsample gaussian_smooth median_filter normalize
imaging.image.adaptive AdaptiveOps adaptive_bin_map adaptive_map_from_bins
imaging.image.noise NoiseOps
imaging.image.morphology MorphologyOps
imaging.image.ops ProcessOps
imaging.image.data register_ops
imaging.image.psf PsfOps richardson_lucy wiener_deconvolve
imaging.volume CameraPath Renderable CellGeometry CameraSample CameraTimeline EvolutionFrame VolumeSequence MeshFields MeshIndex MeshInterpolator MultibandImage population_rgb JointScene RenderResult render StellarLayer TransferFunction VoronoiVolume
plot.image resolve_type_hints cmap_from_colors MapStyle blend_images blend_stack add_colorbar
plot.image.cmaps CmapInfo ColorScheme as_norm cmap_info get_cmap is_log_norm norm_from_stretch register_cmap to_rgba
plot.image.compose ComposeOps compose_maps create_map_mask imshow_compose
plot.merger_tree MergerTreeLayout plot_merger_tree
plot.panels colorbar Panel PanelGrid draw Partition partition
""".strip().splitlines()
ENTRIES = {name: module for module, *names in map(str.split, GROUPS) for name in names}


@pytest.fixture
def imaging_inputs(name):
    before = set(plt.get_fignums())
    ops = OPERATIONS.copy()
    inputs = {
        "image": ImageData(np.arange(1.0, 13.0).reshape(3, 4), extent=(0, 4, 0, 3), units="K"),
        "camera": Camera((1, 1, 1), (0, 0, 1), (2, 2), 2, (4, 3)),
        "gas": VoronoiVolume([[1, 1, 0.5], [1, 1, 1.5]], rho=SimArray([1.0, 3.0], "Msol kpc^-3")),
    }
    if name in {"MeshIndex", "MeshFields", "MeshInterpolator", "CellGeometry"}:
        inputs["mesh"] = VoronoiVolume(
            np.random.default_rng(758).random((9, 3)) * 2, boxsize=2, temp=SimArray(np.full(9, 40.0), "K")
        )
    if name in {"plot_merger_tree", "MergerTreeLayout"}:
        from test_sublink import columns

        from pynbodyext.sublink import SubLinkTree

        inputs["tree"] = SubLinkTree.read(columns())
    if name == "adaptive_map_from_bins":
        import pynbody

        from pynbodyext.calculate import Bin1D, Bin2D

        s = pynbody.new(star=400)
        s["pos"][:, :2] = np.indices((20, 20)).reshape(2, -1).T + 0.5
        s["mass"][:] = 1.0
        s["vel"][:, 2] = 2.0
        inputs["bins2d"] = Bin2D(Bin1D("x", 0, 20, 20), Bin1D("y", 0, 20, 20))(s)
    try:
        yield inputs
    finally:
        if name == "register_ops":
            OPERATIONS.clear()
            OPERATIONS.update(ops)
        for f in set(plt.get_fignums()) - before:
            plt.close(f)


@pytest.mark.parametrize("name", ENTRIES)
def test_imaging_science_example(name, imaging_inputs):
    obj = getattr(import_module("pynbodyext." + ENTRIES[name]), name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    intro, *parts = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    sections = dict(zip(parts[::2], parts[1::2], strict=True))
    assert intro.splitlines()[0].endswith(".")
    assert {"See Also", "Notes", "Examples"} <= sections.keys()
    assert {"Returns", "Attributes"} & sections.keys()
    if name != "Renderable":  # Protocol implementations do not share a constructor.
        names = re.findall(
            r"^\**(\w+(?:, \w+)*) :", sections.get("Parameters", sections.get("Attributes", "")), re.MULTILINE
        )
        documented = {n for group in names for n in group.split(", ")}
        properties = {"value", "label", "units"} if name == "AdaptiveMap" else set()
        assert documented == set(inspect.signature(obj).parameters) | properties
    example = doctest.DocTestParser().get_doctest(doc, imaging_inputs, name, inspect.getfile(obj), 0)
    assert "import " in sections["Examples"] and "assert " in sections["Examples"]
    result = doctest.DocTestRunner().run(example)
    assert result.failed == 0 and result.attempted == len(example.examples) > 0
