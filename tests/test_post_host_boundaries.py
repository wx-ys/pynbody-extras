"""Exercise lazy post hosts in new interpreters, including broken sibling providers."""

import pickle
import subprocess
import sys

import pytest


def probe(source, payload=b""):
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import sys\n" + source],
        input=payload,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_structural_plans_do_not_discover_scientific_posts():
    probe("""
class BlockScientificPosts:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('pynbodyext.extensions.posts.'):
            raise ImportError('blocked unrelated scientific provider')
sys.meta_path.insert(0, BlockScientificPosts())
from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext._assembly import resolve_post
x, y, z = (Bin1D(key, edges=[0,1,2]) for key in 'xyz')
plans = [x['mass.sum'].profile, (x @ y)['count'].image, (x @ y @ z)['mass.sum'].volume,
         x.select('count'), x.profile.select('count')]
for plan in plans:
    assert resolve_post(plan.operation).operation_id == plan.operation
    assert CalculatorBase.from_key(plan.signature_key).signature_key == plan.signature_key
assert not any(m.startswith('pynbodyext.extensions.') for m in sys.modules)
assert plans[1].smooth(sigma=1).operation == 'image.smooth'
assert plans[2].smooth(sigma=1).operation == 'volume.smooth'
assert plans[0].fit().operation == 'profile.fit'
""")


def test_bin_plan_leaves_scientific_hosts_unloaded():
    probe("""
from pynbodyext.calculate import Bin1D
assert Bin1D('x',edges=[0,1])['count'].signature_key
for module in ('images', 'profiles', 'volumes', 'kinematics', 'observations', 'archive', 'executor'):
    assert 'pynbodyext.calculate.bins.' + module not in sys.modules, module
from typing import get_type_hints, get_args, get_origin
from pynbodyext.calculate import BinNDResult
from pynbodyext.calculate.bins import SavedBins
assert get_origin(get_args(get_type_hints(Bin1D.select)["return"])[0]) is SavedBins
assert get_origin(get_type_hints(BinNDResult.select)["return"]) is SavedBins
""")


@pytest.mark.parametrize("base", ["ImagePost", "ProfilePost", "VolumePost"])
def test_value_host_does_not_bootstrap_bin_queries_or_other_hosts(base):
    probe(f"""
from pynbodyext.calculate import {base}
assert {base}.available()
for module in ('nodes', 'result', 'extensions', 'arrays', 'kinematics'):
    assert 'pynbodyext.calculate.bins.' + module not in sys.modules, module
for host, module in (('ImagePost', 'images'), ('ProfilePost', 'profiles'), ('VolumePost', 'volumes')):
    assert ('pynbodyext.calculate.bins.' + module in sys.modules) == (host == {base!r}), module
""")


def test_standalone_image_requests_its_post_view_on_first_use():
    probe("""
from pynbodyext.imaging.image import as_image
im = as_image([[1., 2.]])
assert im.process.smooth.gaussian(sigma=1).shape == (1, 2)
assert 'pynbodyext.calculate' not in sys.modules
assert im.post.image is im
assert abs(im.post.gini() - 1/3) < 1e-12
assert {m.split('.')[2] for m in sys.modules if m.startswith('pynbodyext.extensions.')} == {'image_posts'}
assert 'matplotlib' not in sys.modules
""")


def test_field_plugins_bind_planned_and_measured_fields_without_scanning_other_hosts(tmp_path):
    (tmp_path / "size.py").write_text("""
from dataclasses import dataclass
from pynbodyext.calculate.nodes.post import Post
@dataclass(frozen=True)
class Size(Post[object, int], name="cell_count"):
    family = "field"
    def process(self, value):
        return value.size
""", encoding="utf8")
    probe(f"""
import pynbody
from pynbodyext.extensions import field_posts
from pynbodyext.calculate import Bin1D, Post, CalculatorBase
field_posts.__path__.append({str(tmp_path)!r})
sample = pynbody.new(star=1)
x, y = (Bin1D(key, edges=[-1,0,1]) for key in 'xy')
planned = (x @ y)['count']
measured = planned(sample)
assert 'cell_count' in dir(planned.post) and 'cell_count' in dir(measured.post)
assert {{'covering_fraction','cell_count'}} <= Post.for_family('field').keys()
assert measured.post.cell_count() == 4
operation = planned.post.cell_count()
assert operation.operation == 'field.cell_count'
assert CalculatorBase.from_key(operation.signature_key)(sample) == 4
assert {{m.split('.')[2] for m in sys.modules if m.startswith('pynbodyext.extensions.')}} == {{'field_posts'}}
""")


@pytest.mark.parametrize("family,base", [("image", "ImagePost"), ("volume", "VolumePost"), ("profile", "ProfilePost")])
def test_specialized_hosts_reject_wrong_base(family, base):
    probe(f"""
from pynbodyext.calculate import Post
try:
    class Misplaced(Post[object,int],name="mistagged"):
        family = {family!r}
        def process(self, value):
            return 0
except (TypeError, ValueError) as exc:
    assert {base!r} in str(exc)
else:
    raise AssertionError("Operation would be invisible to its host")
""")


def test_registration_cannot_shadow_a_lazy_operation_or_adapter():
    probe("""
from pynbodyext.calculate import Post, ImagePost
for base, name in ((ImagePost[int], 'smooth'), (Post[object,int], 'volume_plan')):
    try:
        class Duplicate(base, name=name):
            def process(self, value):
                return 0
    except ValueError as exc:
        assert 'already registered' in str(exc)
    else:
        raise AssertionError('duplicate silently claimed an unloaded name')
assert 'gini' in ImagePost.available()
""")


def test_specialized_class_cannot_change_its_host():
    probe("""
from pynbodyext.calculate import ImagePost
try:
    class Renamed(ImagePost[int], name='renamed'):
        family = 'value'
        def process(self, value):
            return 0
except (ValueError, TypeError) as exc:
    assert 'ImagePost' in str(exc)
else:
    raise AssertionError('ImagePost was registered as an ordinary operation')
assert 'pynbodyext.extensions.posts' not in sys.modules
""")


def test_offline_kinematics_uses_only_versioned_saved_columns():
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D, KinematicsPost
    from pynbodyext.calculate.store.base import ValueCodec

    sample = pynbody.new(star=2)
    sample["pos"].units = "kpc"
    sample["vel"].units = "km s^-1"
    sample["vz"][:] = [1, 5]
    sample["light"] = SimArray([1, 3], "erg s^-1")
    xy = Bin1D("x", edges=[-1, 1]) @ Bin1D("y", edges=[-1, 1])
    settings = dict(weight_field="light", systemic_velocity="1000 m s^-1")
    requests = xy.queries.kinematics(**settings).required
    assert requests == KinematicsPost(**settings).requires
    saved = xy.select(*requests)(sample)
    probe("""
import pickle
from pynbodyext.calculate import KinematicsPost
from pynbodyext.calculate.store.base import ValueCodec
saved = ValueCodec(portable_only=True).decode(pickle.loads(sys.stdin.buffer.read()))
settings = dict(weight_field='light', systemic_velocity='1000 m s^-1')
assert abs(KinematicsPost(**settings).apply(saved).velocity[0,0] - 3) < 1e-10
assert abs(saved.kinematics(**settings).velocity[0,0] - 3) < 1e-10
assert 'pynbodyext.extensions.bin_derived' not in sys.modules
""", pickle.dumps(ValueCodec(portable_only=True).encode(saved)))


def test_base_nodes_recognize_calculators_without_bootstrapping_readers():
    probe("""
from pynbodyext.calculate.nodes import CalculatorBase
from pynbodyext.calculate.interfaces import is_calculator_node
assert is_calculator_node(CalculatorBase())
assert not is_calculator_node(object())
for module in ("pipeline", "serde", "filters", "expr", "transforms"):
    assert "pynbodyext.calculate.nodes." + module not in sys.modules, module
""")
