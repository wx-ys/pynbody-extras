"""Check failure recovery and standalone value reads in clean interpreters."""

import subprocess
import sys

import pytest


def probe(source):
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import sys\n" + source], check=False, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_count_and_invalidation_need_no_renderer():
    probe("""
import pynbody
class Block:
    def find_spec(self, fullname, *args):
        if fullname.startswith(("pynbodyext.calculate.bins._sph", "pynbodyext.calculate.bins.sph_render")):
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from pynbodyext.calculate import Bin1D
sim = pynbody.new(star=2)
grid = Bin1D("x", edges=[-1, 1])(sim)
assert grid["count"].item() == 2
grid._invalidate_extension_caches()
assert grid["count"].item() == 2
""")


def test_query_metadata_is_independent_of_live_registries():
    probe("""
from pynbodyext.calculate import ProfileData
profile = ProfileData(provenance={"a": {"bin_query": ("bin-query/v1", "original", 7, (), ())}, "b": {}})
assert profile.query_name("a") == "original"
assert profile.query_name("b") is None
for name in ("extensions", "registries", "statistics", "result"):
    assert "pynbodyext.calculate.bins." + name not in sys.modules, name
""")


_VALUES = """
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.util.camera import Camera
codec = ValueCodec(portable_only=True)
camera = Camera([0, 0, 0], [0, 0, 1], 4, 5, (3, 2))
"""


def test_camera_and_image_round_trip_without_calculator_hosts():
    probe(
        _VALUES
        + """
assert codec.decode(codec.encode(camera)).resolution == camera.resolution
assert "pynbodyext.imaging.image" not in sys.modules
from pynbodyext.imaging.image import as_image
image = as_image([[1., 2.]]).process.smooth.gaussian(sigma=1)
restored = codec.decode(codec.encode(image))
assert restored.ops == image.ops and (restored.data == image.data).all()
for name in ("images", "profiles", "volumes", "observations", "voronoi"):
    assert "pynbodyext.calculate.bins." + name not in sys.modules, name
assert "pynbodyext.imaging.volume" not in sys.modules
"""
    )


_INTERRUPT = """
from importlib.machinery import PathFinder
class Broken:
    def find_spec(self, name, path, *args):
        if name == owner:
            spec = PathFinder.find_spec(name, path)
            execute = spec.loader.exec_module
            def fail(mod):
                execute(mod)
                raise ImportError("after registration")
            spec.loader.exec_module = fail
            return spec
hook = Broken()
sys.meta_path.insert(0, hook)
for _ in range(2):
    try:
        action()
    except ImportError as exc:
        assert "after registration" in str(exc)
    else:
        raise AssertionError("used stale registration after failed import")
    assert owner not in sys.modules
sys.meta_path.remove(hook)
"""


def test_interrupted_visual_reader_cannot_be_used_until_import_succeeds():
    probe(
        _VALUES
        + """
owner = "pynbodyext.calculate.bins._visual_values"
payload = codec.encode(camera)
def action():
    return codec.decode(payload)
"""
        + _INTERRUPT
        + """
assert action().resolution == camera.resolution
assert owner in sys.modules
"""
    )


def test_explicit_factory_override_survives_other_reader_activation():
    probe(
        _VALUES
        + """
from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.imaging.image import as_image
register_node_factory("camera_v1", lambda data: "custom")
assert codec.decode(codec.encode(as_image([[1.]]))).shape == (1, 1)
assert codec.decode(codec.encode(camera)) == "custom"
"""
    )


def test_calculator_codecs_reject_an_interrupted_layer():
    probe(
        """
from pynbodyext.calculate.interfaces import decode_calculator_payload, encode_calculator_payload
owner = "pynbodyext.calculate.nodes.serde"
def action():
    # A lambda payload is rejected inside the callback without triggering
    # another module import. A stale callback would raise ValueError here.
    return decode_calculator_payload({"node": "lambda_property"})
"""
        + _INTERRUPT
        + """
obj = decode_calculator_payload({"node": "constant_property", "value": 42})
assert encode_calculator_payload(obj)[0]["value"] == 42
assert owner in sys.modules
"""
    )


def test_custom_codecs_and_factories_work_without_their_default_owners():
    probe("""
from pynbodyext.calculate.interfaces import (
    decode_calculator_payload, encode_calculator_payload, is_calculator_node,
    make_node, register_calculator_layer, register_node_factory,
)
register_calculator_layer(
    is_node=lambda obj: obj == 7,
    encode=lambda obj, **kwargs: ({"id": obj}, True, (), ()),
    decode=lambda payload: payload["id"],
)
assert is_calculator_node(7)
assert decode_calculator_payload(encode_calculator_payload(7)[0]) == 7
register_node_factory("pipeline", lambda: 9)
register_node_factory("example", lambda: 77)
assert make_node("pipeline") == 9 and make_node("example") == 77
assert "pynbodyext.calculate.nodes" not in sys.modules

from functools import wraps
from pynbodyext.calculate.nodes import Pipeline, serde
assert make_node("pipeline") == 9 and is_calculator_node(7)
@wraps(Pipeline)
def wrapped():
    return 11
register_node_factory("pipeline", wrapped)
assert make_node("pipeline") == 11
register_calculator_layer(is_node=serde._is_calculator, encode=serde.encode_calculator, decode=serde.decode_calculator)
assert not is_calculator_node(7)
assert is_calculator_node(decode_calculator_payload({"node": "constant_property", "value": 42}))
""")


@pytest.mark.parametrize("host", ["images", "profiles", "volumes"])
def test_interrupted_host_import_can_be_retried(host):
    probe(
        f"""
from importlib import import_module
from pynbodyext.imaging.image import as_image
owner = "pynbodyext.calculate.bins.{host}"
image = as_image([[1., 2.]])
def action():
    if owner.endswith(".images"):
        return image.post
    return import_module(owner)
"""
        + _INTERRUPT
        + """
action()
module = sys.modules[owner]
host = getattr(module, owner.split(".")[-1][:-1].title() + "Post")
assert host.available()
if owner.endswith(".images"):
    assert abs(image.post.gini() - 1/3) < 1e-12
    assert "gini" in dir(image.post)
"""
    )
