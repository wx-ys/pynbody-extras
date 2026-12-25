"""Check that value hosts discover independent operations without importing their implementations."""

import ast
import pickle
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import get_type_hints

import pytest
from import_graph import runtime_importers

import pynbodyext

HOSTS = (
    ("profiles", "profile_posts", "ProfilePost", "Fit PeakBar"),
    ("images", "image_posts", "ImagePost", "Gini M20 ImageClumps Isophote PSF Smooth Noise"),
    ("volumes", "volume_posts", "VolumePost", "VolumeSmooth VolumeGradient VolumeSlice VolumeProjection"),
)


@pytest.mark.parametrize("legacy,host,base,names", HOSTS)
def test_host_declarations_and_public_operation_paths(legacy, host, base, names):
    root = Path(pynbodyext.__file__).parent
    old = import_module(f"pynbodyext.calculate.bins.{legacy}")
    operations = getattr(old, base).available()
    owners = {}
    for source in (root / "extensions" / host).glob("*.py"):
        for item in ast.parse(source.read_text(encoding="utf-8")).body:
            if isinstance(item, ast.ClassDef):
                owners[item.name] = source.stem
    for name in names.split():
        assert name in owners, f"{name} belongs to {host}"
        provider = import_module(f"pynbodyext.extensions.{host}.{owners[name]}")
        assert not hasattr(old, name)
        entry = getattr(import_module("pynbodyext.calculate"), name)
        assert entry is getattr(provider, name) is operations[entry.name]
        assert entry.__module__ == provider.__name__
        assert pickle.loads(pickle.dumps(entry)) is entry
        assert get_type_hints(entry.__init__)["return"] is type(None)
        assert get_type_hints(entry.process)["return"] is not None


def test_discovering_image_operations_keeps_pixels_and_other_providers_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pynbodyext.calculate import ImagePost
assert "pynbodyext.imaging.image" not in sys.modules
class Custom(ImagePost[int], name="custom_pixels"):
    def process(self, image):
        return image.data.size
assert "pynbodyext.imaging.image" not in sys.modules
ops = ImagePost.available()
assert ops["custom_pixels"] is Custom
assert {"psf", "smooth", "gini", "m20"} <= ops.keys()
assert "pynbodyext.imaging.image" not in sys.modules
assert not any(k.startswith(("pynbodyext.extensions.profile_posts.", "pynbodyext.extensions.volume_posts."))
               for k in sys.modules)
from pynbodyext.imaging.image import as_image
assert as_image([[1., 3.]]).post.custom_pixels() == 2
""",
        ],
        check=True,
    )


def test_image_and_volume_smoothing_use_different_plan_types():
    from pynbodyext.calculate import Bin1D, ImagePlan, ImagePost, VolumePlan, VolumePost

    x, y, z = (Bin1D(key, edges=[0, 1, 2]) for key in "xyz")
    image_op = ImagePost.available()["smooth"]
    volume_op = VolumePost.available()["smooth"]
    image = image_op(sigma=1)((x @ y)["mass.sum"].image)
    volume = volume_op(sigma=1)((x @ y @ z)["mass.sum"].volume)
    assert isinstance(image, ImagePlan) and image.operation == "image.smooth"
    assert isinstance(volume, VolumePlan) and volume.operation == "volume.smooth"


def test_grid_and_projection_adapters_have_no_provider_back_edges():
    root = Path(pynbodyext.__file__).parent
    bins = "pynbodyext.calculate.bins."
    graph = runtime_importers(root / "calculate" / "bins", package_root=root.parent)
    profile_adapter = bins + "_adapters.profiles"
    image_adapter = bins + "_adapters.volume_image"
    assert profile_adapter in graph[bins + "profiles"]
    assert bins + "extensions" not in graph[bins + "profiles"]
    assert bins + "extensions" in graph[profile_adapter]
    for host in ("volumes", "voronoi", "_volume_ops"):
        assert image_adapter in graph[bins + host]
        assert bins + "images" not in graph[bins + host]
    posts = runtime_importers(root / "extensions" / "volume_posts", package_root=root.parent)
    assert not any(bins + "images" in targets for targets in posts.values())
    for path in (profile_adapter, image_adapter):
        assert not any(
            item.startswith(("pynbodyext.extensions.", bins + "profiles", bins + "volumes"))
            for item in graph[path]
        )


def test_profile_query_name_only_reads_recorded_metadata():
    from pynbodyext.calculate import ProfileData

    profile = ProfileData(provenance={"shown": {"bin_query": ("bin-query/v1", "original", 7, (), ())}, "bare": {}})
    assert profile.query_name("shown") == "original"
    assert profile.query_name("bare") is None
