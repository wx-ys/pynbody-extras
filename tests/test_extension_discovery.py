"""End-to-end contracts for independently installed package providers."""

import subprocess
import sys

import pytest


def run_probe(code, *args, stdin=""):
    probe = subprocess.run(
        [sys.executable, "-B", "-c", code, *args], check=False, input=stdin, text=True, capture_output=True, timeout=60
    )
    assert probe.returncode == 0, probe.stderr
    return probe.stdout


def test_builtin_recipe_is_independent_of_import_order():
    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import PositionVelocity, PPVCube, PPVSpectrum

    grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    source = PPVCube(grid, [-20, 0, 20])
    keys = [op(source).signature_key for op in (PPVSpectrum(), PositionVelocity())]
    run_probe(
        """
import sys
from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.nodes.recipes import signature_from_key
keys = sys.stdin.read().splitlines()
assert len(keys) == 2
for key in keys:
    signature_from_key(key)
assert 'pynbodyext.properties' not in sys.modules
for key in keys:
    assert CalculatorBase.from_key(key).signature_key == key
""",
        stdin="\n".join(keys),
    )


def test_builtin_queries_and_disclosure_do_not_activate_providers():
    run_probe("""
import sys
from pynbodyext import disclose
disclose("registry/derived/count")
assert 'pynbodyext.calculate' not in sys.modules
import pynbody
from pynbodyext.calculate import Bin1D
s = pynbody.new(star=2)
s["mass"][:] = [1, 3]
g = Bin1D("x", edges=[-1,1])(s)
assert g["count"][0] == 2 and g["mass.sum"][0] == 4
assert not any(m.startswith("pynbodyext.extensions.") for m in sys.modules)
assert 'pynbodyext.imaging.image' not in sys.modules
assert g.queries.fourier().amplitude.name == 'A2'
assert 'pynbodyext.extensions.bin_derived' in sys.modules
assert 'pynbodyext.extensions.image_posts' not in sys.modules
""")


@pytest.mark.parametrize(
    ("group", "base", "family"),
    [
        ("posts", "Post[int, int]", "value"),
        ("profile_posts", "ProfilePost[int]", "profile"),
        ("image_posts", "ImagePost[int]", "image"),
        ("volume_posts", "VolumePost[int]", "volume"),
        ("field_posts", "Post[int, int]", "field"),
    ],
)
def test_one_new_file_is_sufficient(tmp_path, group, base, family):
    (tmp_path / "extra.py").write_text(
        f"""
from pynbodyext.calculate import Post, ProfilePost, ImagePost, VolumePost
class Probe({base}, name="first_use_probe", version=4):
    family = "{family}"
    def process(self, value):
        return 8
""",
        encoding="utf8",
    )
    (tmp_path / "_helper.py").write_text("raise AssertionError('private helper imported')", encoding="utf8")
    run_probe(
        """
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import sys
from pynbodyext.calculate import Post, ProfilePost, ImagePost, VolumePost
group, base, family, folder = sys.argv[1:]
package = import_module("pynbodyext.extensions." + group)
package.__path__.append(folder)
assert package.__name__ + '.extra' not in sys.modules
def lookup(_):
    return globals()[base].available()["first_use_probe"]
with ThreadPoolExecutor(6) as pool:
    classes = list(pool.map(lookup, range(18)))
assert all(t is classes[0] for t in classes)
assert classes[0].operation_id == family + ".first_use_probe"
assert classes[0].version == 4
assert "_helper" not in vars(package)
""",
        group,
        base.split("[")[0],
        family,
        str(tmp_path),
    )


def test_bad_provider_cannot_leave_a_partly_usable_family(tmp_path):
    (tmp_path / "broken.py").write_text(
        """
from pynbodyext.calculate import ImagePost
class Partial(ImagePost[int], name="unfinished"):
    def process(self, image):
        return 0
import pynbodyext.extensions.image_posts as folder
folder.declared.set()
assert folder.release.wait(15)
raise ValueError("invalid probe")
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
from pynbodyext.calculate import ImagePost, ProfilePost
import pynbodyext.extensions.image_posts as folder
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pynbodyext.calculate.nodes.post import _OPERATIONS
folder.__path__.append(sys.argv[1])
folder.declared, folder.release = Event(), Event()
with ThreadPoolExecutor(max_workers=4) as pool:
    readers = [pool.submit(ImagePost.available) for _ in range(4)]
    try:
        assert folder.declared.wait(15)
        assert not any(name.startswith("image.") for name in _OPERATIONS)
    finally:
        folder.release.set()
    for reader in readers:
        exc = reader.exception(timeout=15)
        assert isinstance(exc, RuntimeError) and 'invalid probe' in str(exc), exc
assert not any(name.startswith("image.") for name in _OPERATIONS)
assert "bar" in ProfilePost.available()
""",
        str(tmp_path),
    )


@pytest.mark.parametrize(
    ("group", "definition", "reason"),
    [
        (
            "profile_posts",
            """
from pynbodyext.calculate import ImagePost
class Misplaced(ImagePost[int], name="wrong"):
    def process(self, value):
        return 0
""",
            "extensions/image_posts",
        ),
        (
            "properties",
            """
from pynbodyext.calculate import PostprocessorBase
@PostprocessorBase.dataclass
class Misplaced(PostprocessorBase[int]):
    def process(self, value):
        return 0
""",
            "extensions/postprocessors",
        ),
        (
            "posts",
            """
from pynbodyext.calculate import Post
class Duplicate(Post[int, int], name="ppv_spectrum"):
    def process(self, value):
        return 0
""",
            "already registered",
        ),
        (
            "bin_derived",
            """
from pynbodyext.calculate import derived
@derived(name="A2", version=9, requires=("count",))
def duplicate(grid):
    return grid["count"]
""",
            "already registered",
        ),
    ],
)
def test_invalid_providers_report_the_module_and_cause(tmp_path, group, definition, reason):
    (tmp_path / "zz_invalid.py").write_text(definition, encoding="utf8")
    run_probe(
        """
from importlib import import_module
import sys
from pynbodyext import _assembly
from pynbodyext.calculate import Bin1D
group, folder, reason = sys.argv[1:]
import_module("pynbodyext.extensions."+group).__path__.append(folder)
try:
    if group == "properties":
        import_module("pynbodyext.extensions.properties.zz_invalid")
    else:
        _assembly.ensure(group)
except (RuntimeError, ValueError) as exc:
    assert "zz_invalid" in str(exc) and reason in str(exc), str(exc)
else:
    raise AssertionError("invalid provider was accepted")
Bin1D("x")["count"]
""",
        group,
        str(tmp_path),
        reason,
    )


def test_complete_post_catalogue_qualifies_ambiguous_names_after_reverse_import_order():
    run_probe("""
from pynbodyext.calculate import Post, VolumePost, ImagePost
volume = VolumePost.available()["smooth"]
image = ImagePost.available()["smooth"]
catalogue = Post.available()
assert "smooth" not in catalogue
assert catalogue["volume.smooth"] is volume
assert catalogue["image.smooth"] is image
operations = Post.qualified()
assert operations["image.smooth"] is image
assert operations["volume.smooth"] is volume
assert set(ImagePost.qualified()) == {op.operation_id for op in ImagePost.available().values()}
""")


def test_user_registration_cannot_take_a_lazy_default():
    run_probe("""
from pynbodyext.calculate import derived, Bin1D
try:
    @derived(name='A2',version=2)
    def override(grid):
        return grid['count']
except KeyError as exc:
    assert 'already registered' in str(exc)
else:
    raise AssertionError('unexpected replacement of A2')
assert Bin1D('rxy').queries.fourier().amplitude.name == 'A2'
""")


def test_cross_host_collaboration_uses_only_declared_columns(tmp_path):
    bins, profiles = tmp_path / "bins", tmp_path / "profiles"
    bins.mkdir()
    profiles.mkdir()
    (bins / "population.py").write_text(
        """
from pynbodyext.calculate.bins.extensions import derived
@derived(name="demo_populated", version=1, requires=("count",))
def populated(grid, *, minimum=1):
    return grid["count"] >= minimum
""",
        encoding="utf8",
    )
    (profiles / "occupancy.py").write_text(
        """
from dataclasses import dataclass
from pynbodyext.calculate.bins.profiles import ProfilePost
@dataclass(frozen=True)
class Occupied(ProfilePost[int], name="demo_occupied", version=1,
               axis="x", requires=("demo_populated",)):
    def process(self, value):
        return int(value.columns["demo_populated"].sum())
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
import pynbody
from pynbody.array import SimArray
from pynbodyext.calculate import Bin1D, CalculatorBase, ProfilePost
from pynbodyext.extensions import bin_derived, profile_posts
bin_derived.__path__.append(sys.argv[1])
profile_posts.__path__.append(sys.argv[2])
assert "demo_occupied" in ProfilePost.available()
assert bin_derived.__name__ + ".population" not in sys.modules
s = pynbody.new(star=3)
s["x"] = SimArray([.25,.75,1.25], "kpc")
x = Bin1D("x", edges=[0,1,2,3])
grid = x(s)
assert grid["demo_populated"].tolist() == [True,True,False]
assert grid.profile.post.demo_occupied() == 2
assert x.select("demo_populated")(s).profile.post.demo_occupied() == 2
job = x.profile.post.demo_occupied()
assert CalculatorBase.from_key(job.signature_key)(s) == 2
""",
        str(bins),
        str(profiles),
    )


def test_direct_bin_import_does_not_discover_before_its_hook_exists(tmp_path):
    (tmp_path / "mixed_probe.py").write_text(
        """
from pynbodyext.calculate import derived
calls = 0

@derived(name="mixed_first", version=1, requires=("count",))
def first(grid):
    return grid["count"]

def register():
    global calls
    calls += 1

    @derived(name="mixed_second", version=1, requires=("count",))
    def second(grid):
        return grid["count"]
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
import pynbodyext.extensions.bin_derived as family
family.__path__.append(sys.argv[1])
from pynbodyext.extensions.bin_derived import mixed_probe
assert mixed_probe.calls == 0
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry
for _ in range(2):
    assert {"mixed_first", "mixed_second"} <= set(registry.derived_keys())
assert mixed_probe.calls == 1
assert registry.definition("count").provider is None
assert registry.definition("mixed_second").provider == mixed_probe.__name__
""",
        str(tmp_path),
    )


def test_provider_cannot_enumerate_its_own_partially_initialized_family(tmp_path):
    (tmp_path / "recursive.py").write_text(
        'from pynbodyext.calculate import Post\nPost.for_family("field")\n', encoding="utf8"
    )
    run_probe(
        """
import sys
import pynbodyext.extensions.field_posts as family
family.__path__.append(sys.argv[1])
from pynbodyext.calculate import Post
for _ in range(2):
    try:
        Post.for_family("field")
    except RuntimeError as exc:
        assert "recursive" in str(exc) and "during discovery" in str(exc)
    else:
        raise AssertionError("Returned a partial operation list")
""",
        str(tmp_path),
    )


def test_failed_bin_discovery_discards_fields_and_factories(tmp_path):
    (tmp_path / "zzz_broken.py").write_text(
        """
from pynbodyext.calculate import BinNDResult, query_factory
@BinNDResult.derived("partial_column")
def early(grid):
    return grid["count"]
@query_factory
def partial_factory():
    return "partial_column"
def register():
    import pynbodyext.extensions.bin_derived as folder
    from pynbodyext.calculate.bins.builtins.basic import _count
    BinNDResult.derived("partial_alias")(_count)
    folder.declared.set()
    assert folder.release.wait(15)
    raise RuntimeError("after registration")
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
from pynbodyext.calculate import BinNDResult
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry
from pynbodyext.calculate.bins.science import _FACTORIES, ScienceQueries
import pynbodyext.extensions.bin_derived as folder
folder.__path__.append(sys.argv[1])
from concurrent.futures import ThreadPoolExecutor
from threading import Event
before = dict(registry.derived._specs[BinNDResult])
folder.declared, folder.release = Event(), Event()
with ThreadPoolExecutor(max_workers=4) as pool:
    readers = [pool.submit(registry.definition, 'partial_column') for _ in range(4)]
    try:
        assert folder.declared.wait(15)
        assert registry.derived._specs[BinNDResult] == before
        assert _FACTORIES == {}
        assert registry.definition("count") is before["count"]
    finally:
        folder.release.set()
    for reader in readers:
        exc = reader.exception(timeout=15)
        assert isinstance(exc, RuntimeError) and 'after registration' in str(exc), exc
assert registry.derived._specs[BinNDResult] == before
assert _FACTORIES == {}
assert 'partial_factory' not in vars(ScienceQueries)
assert registry.definition('count') is before['count']
""",
        str(tmp_path),
    )


def test_failed_discovery_cannot_change_the_global_bin_language(tmp_path):
    (tmp_path / "zzz_bad.py").write_text(
        """
from pynbodyext.calculate.bins import BinAxis, BinNDResult, register_bin_algorithm, statistic
from pynbodyext.calculate.bins.statistics import BinStatisticBase
from pynbodyext.calculate.interfaces import register_node_factory, register_calculator_layer

def register():
    def statistic_class():
        class Bad(BinStatisticBase):
            example_name = 'uncommitted'
    actions = (
        lambda: statistic('uncommitted', version=1)(lambda values: 42),
        statistic_class,
        lambda: BinNDResult.register_transform('uncommitted', lambda values: values * 2),
        lambda: BinAxis.register_property('uncommitted', lambda axis: axis.widths),
        lambda: BinAxis.register_axis_measure('uncommitted', lambda axis: axis.widths),
        lambda: BinAxis.register_measure_type('linear', lambda axis: axis.widths * 3, overwrite=True),
        lambda: register_bin_algorithm('uncommitted', lambda *args: [0, 1]),
        lambda: register_node_factory('pipeline', lambda: None),
        lambda: register_calculator_layer(is_node=bool, encode=dict, decode=dict),
    )
    for action in actions:
        try:
            action()
        except ValueError as exc:
            assert 'discovery' in str(exc), str(exc)
        else:
            raise AssertionError("Accepted a global declaration during discovery")
    raise RuntimeError('failed after rejecting all global declarations')
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
from pynbodyext import _assembly
from pynbodyext.extensions import bin_derived
from pynbodyext.calculate.bins import BinAxis, BinNDResult, register_bin_algorithm, statistic
from pynbodyext.calculate.bins.statistics import get_statistic, PIPELINE_PARSER
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry
bin_derived.__path__.append(sys.argv[1])
linear = registry.measure_types["linear"]
try:
    _assembly.ensure('bin_derived')
except RuntimeError as exc:
    assert 'failed after rejecting all global declarations' in str(exc), str(exc)
else:
    raise AssertionError("Expected discovery to fail")
assert get_statistic('uncommitted') is None
assert not PIPELINE_PARSER.known('uncommitted')
assert registry.measure_types["linear"] is linear
for table in (registry.algorithms, registry.measures, registry.axis_properties):
    assert "uncommitted" not in table
assert registry.definition("count") is not None
statistic("uncommitted", version=1)(lambda values: 42)
BinNDResult.register_transform("uncommitted", lambda values: values * 2)
assert PIPELINE_PARSER.known("uncommitted")
assert get_statistic("uncommitted") is not None
""",
        str(tmp_path),
    )


def test_failed_discovery_cannot_consume_another_hosts_declarations(tmp_path):
    (tmp_path / "zzz_bad.py").write_text(
        """
from pynbodyext.calculate import BinNDResult, ProfilePost
from pynbodyext.calculate.bins.builtins.basic import _count
assert 'bar' in ProfilePost.available()
try:
    BinNDResult.derived('cross_host_count')(_count)
except ValueError:
    pass
from pynbodyext.extensions.volume_posts import transforms
raise RuntimeError("invalid image provider")
""",
        encoding="utf8",
    )
    run_probe(
        """
import sys
from pynbodyext.extensions import image_posts
from pynbodyext.calculate import ImagePost, VolumePost
image_posts.__path__.append(sys.argv[1])
try:
    ImagePost.available()
except RuntimeError as exc:
    assert "zzz_bad" in str(exc), str(exc)
else:
    raise AssertionError("Expected discovery to fail")
from pynbodyext.calculate import ProfilePost
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
assert 'bar' in ProfilePost.available()
assert DEFAULT_REGISTRY.definition('count').provider is None
assert DEFAULT_REGISTRY.definition('cross_host_count') is None
assert {"smooth", "gradient", "project", "slice"} <= set(VolumePost.available())
""",
        str(tmp_path),
    )
