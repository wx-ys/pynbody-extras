"""Exercise detached readers and scientific functions without live calculator hosts."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("statement", "blocked"),
    [
        (
            "from pynbodyext.imaging.image import as_image; from pynbodyext.imaging.volume import MultibandImage; "
            "from pynbodyext.calculate.store.codec import ValueCodec; c=ValueCodec(); "
            "v=MultibandImage({'r':as_image([[1.]]), 'g':as_image([[2.]])}); "
            "assert list(c.decode(c.encode(v)).bands)==['r','g']",
            ("calculate.bins.volumes", "calculate.nodes.pipeline"),
        ),
        (
            "from pynbodyext.viz import image; assert image([[1.,2.]]).data.shape == (1, 2)",
            ("calculate.bins.executor", "calculate.bins.observations"),
        ),
        (
            "from pynbodyext.viz import panels, image; from matplotlib import use; use('Agg'); "
            "grid=panels({'m':image([[1.,2.]])}); assert grid['m'].image.data.shape==(1,2)",
            ("calculate.bins.executor", "calculate.bins.observations", "viz.scenes"),
        ),
        (
            "from pynbodyext.properties import ParamSum; ParamSum('mass')",
            ("filters.filt", "kernels.weighted_quantiles", "calculate.bins._weighted_quantiles"),
        ),
        (
            "from pynbodyext.properties import ppv_spectrum, position_velocity",
            ("calculate.nodes", "extensions.posts"),
        ),
        (
            "from pynbodyext.properties import DehnenResult; "
            "from pynbodyext.calculate.store.measurements import Measurement; "
            "assert isinstance(Measurement.restore(DehnenResult.record_type(), {}), DehnenResult)",
            ("calculate.nodes",),
        ),
    ],
)
def test_detached_operations(statement, blocked):
    program = f"""
import sys
class Block:
    def find_spec(self, name, *args):
        if name.removeprefix('pynbodyext.') in {blocked!r}:
            raise ImportError(name)
sys.meta_path.insert(0, Block())
{statement}
"""
    proc = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_shared_helpers_have_multiple_extension_consumers():
    from import_graph import runtime_importers

    root = Path(__file__).resolve().parents[1]
    graph = runtime_importers(root / "pynbodyext", package_root=root)
    for module in graph:
        if not module.startswith("pynbodyext.extensions._shared."):
            continue
        consumers = {
            source.split(".")[2] for source, imports in graph.items()
            if source.startswith("pynbodyext.extensions.") and module in imports
        } - {"_shared"}
        assert len(consumers) >= 2, (module, consumers)


def test_host_shortcuts_follow_registered_options():
    """Compare named arguments and defaults without requiring new operations to add a shortcut."""
    from inspect import signature

    from pynbodyext.calculate import Post
    from pynbodyext.calculate.bins import images, nodes, profiles, volumes

    groups = {
        "image": (images.ImagePlan,),
        "profile": (profiles.ProfileData, profiles.ProfilePlan, profiles.GridProfiles, profiles.GridProfilePlan),
        "volume": (volumes.VolumeData, volumes.VolumePlan),
        "field": (nodes.MapJob,),
    }

    def defaults(call):
        return {name: p.default for name, p in signature(call).parameters.items() if name != "self"}

    for family, owners in groups.items():
        operations = Post.for_family(family)
        for owner in owners:
            shortcuts = set(operations).intersection(vars(owner))
            assert shortcuts, owner
            for name in shortcuts:
                assert defaults(getattr(owner, name)) == defaults(operations[name]), (owner, name)
