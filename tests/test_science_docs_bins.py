"""Execute examples of live bin plans, measured fields and reduction protocols."""

import doctest
import inspect
import re

import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import bins as b
from pynbodyext.calculate.bins import statistics as st
from pynbodyext.extensions.posts.conditional import Conditional
from pynbodyext.extensions.field_posts.coverage import ColumnCoverage
from pynbodyext.extensions.image_posts.morphology import ImageClumps, Isophote
from pynbodyext.calculate.bins.images import ImagePlan, ImagePost, ImageTransform, ProjectionImage
from pynbodyext.calculate.bins.kinematics import KinematicsResult
from pynbodyext.calculate.bins.observations import ObservationPlan, RenderPlan, view
from pynbodyext.calculate.bins.profiles import AbundanceGradientResult, ProfilePost
from pynbodyext.calculate.bins.registries import AXIS_MEASURE_TYPES, AXIS_MEASURES, AXIS_PROPERTIES, DEFAULT_REGISTRY
from pynbodyext.extensions.profile_posts.stellar import AbundanceGradient, SpinAngle
from pynbodyext.extensions.volume_posts.transforms import VolumeGradient, VolumeSmooth
from pynbodyext.calculate.bins.volumes import VolumePlan, VolumePost, VolumeTransform, VoronoiProjection
from pynbodyext.extensions.volume_posts.projections import VolumeProjection, VolumeSlice

POSTS = (
    Conditional,
    ColumnCoverage,
    ImageClumps,
    ImagePlan,
    ImagePost,
    ImageTransform,
    Isophote,
    ProjectionImage,
    KinematicsResult,
    ObservationPlan,
    RenderPlan,
    view,
    AbundanceGradientResult,
    ProfilePost,
    AbundanceGradient,
    SpinAngle,
    VolumeGradient,
    VolumePlan,
    VolumePost,
    VolumeProjection,
    VolumeSlice,
    VolumeSmooth,
    VolumeTransform,
    VoronoiProjection,
)
PLANS = (
    b.Bin1D,
    b.BinND,
    b.SavedBins,
    b.BinNDResult,
    b.SubBinNDResult,
    b.Field1D,
    b.Field2D,
    b.Field3D,
    b.BinsArray,
    b.BinQuery,
    b.ProfileData,
    b.derived,
    b.statistic,
    b.register_pipeline_transform,
    b.register_bin_algorithm,
    b.BinAxis,
    b.BinAxis.register_axis_measure,
    b.BinAxis.register_property,
    b.BinAxis.register_measure_type,
    b.BinAxisAccessor,
    b.BinParticlesAccessor,
    b.has_axis,
    b.has_axes,
)
REDUCTIONS = (
    st.weighted_percentiles,
    st.bucketed_weighted_percentiles,
    st.Mean,
    st.Median,
    st.Sum,
    st.Percentile,
    st.RMS,
    st.Dispersion,
    st.get_statistic,
    st.parse_pipeline_key,
    st.apply_pipeline,
    st.BinNDStatAccessor,
    st.BinStatisticBase,
)
RESULTS = {
    KinematicsResult: set(KinematicsResult.__annotations__),
    AbundanceGradientResult: set(AbundanceGradientResult.__annotations__),
    b.SavedBins: {"axes", "shape_bins"},
    b.BinNDResult: {"axes", "shape_bins", "sim"},
    b.SubBinNDResult: {"axes", "shape_bins", "sim"},
    b.Field1D: {"bins", "name", "profile"},
    b.Field2D: {"bins", "name", "image"},
    b.Field3D: {"bins", "name", "volume"},
    b.BinsArray: {"bins", "name", "provenance"},
    b.BinQuery: {"name", "version", "params"},
    b.ProfileData: set(b.ProfileData.__annotations__),
}


@pytest.fixture
def particles():
    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    sim["vel"] = SimArray([[0.0, 0.0, 1.0]] * 3, "km s^-1")
    sim["O"] = SimArray([0.01, 0.01, 0.1], "1")
    sim["H"] = SimArray([0.5] * 3, "1")
    return sim


@pytest.fixture
def local_bin_registries(monkeypatch):
    """Keep example extensions local to their own test."""
    registry = DEFAULT_REGISTRY
    # A copied table must include the discovered providers before isolating examples.
    registry.derived_keys()
    monkeypatch.setitem(registry.derived._specs, b.BinNDResult, registry.derived._specs[b.BinNDResult].copy())
    monkeypatch.setattr(registry.stat, "_classes", registry.stat._classes.copy())
    monkeypatch.setattr(registry.pipeline, "_transforms", registry.pipeline._transforms.copy())
    monkeypatch.setattr(registry.pipeline, "versions", registry.pipeline.versions.copy())
    original = [
        (table, table.copy()) for table in (b.BIN_ALGORITHMS, AXIS_MEASURE_TYPES, AXIS_MEASURES, AXIS_PROPERTIES)
    ]
    yield
    for table, saved in original:
        table.clear()
        table.update(saved)


@pytest.mark.parametrize("entry", PLANS + REDUCTIONS + POSTS, ids=lambda item: item.__name__)
def test_bins_docstrings_and_examples(entry, particles, local_bin_registries):
    doc = inspect.cleandoc(entry.__doc__ or "")
    summary, *blocks = re.split(r"^([\w ]+)\n-+\n", doc, flags=re.MULTILINE)
    assert summary.splitlines()[0].endswith(".")
    sections = dict(zip(blocks[::2], blocks[1::2], strict=True))
    assert {"See Also", "Notes", "Examples"} <= sections.keys()
    if entry in RESULTS:
        assert "Attributes" in sections
        assert RESULTS[entry] <= set(re.findall(r"^(\w+) : ", sections["Attributes"], re.MULTILINE))
    elif not inspect.signature(entry).parameters:
        assert "Returns" in sections
    else:
        assert {"Parameters", "Returns"} <= sections.keys()
        entries = re.findall(r"^\*?(\w+(?:, \w+)*) : .+\n    \S", sections["Parameters"], re.MULTILINE)
        assert {name for group in entries for name in group.split(", ")} == set(inspect.signature(entry).parameters)
    assert "from pynbodyext.calculate" in sections["Examples"]
    test = doctest.DocTestParser().get_doctest(doc, {"sim": particles}, entry.__name__, inspect.getfile(entry), 0)
    assert any(case.want or "assert" in case.source for case in test.examples)
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted == len(test.examples)


def test_raw_array_statistic_uses_the_same_registered_reducer():
    import numpy as np

    mean = st.get_statistic("mean")
    assert mean(np.array([10., 30.]), np.array([1., 3.])) == 25


def test_statistic_lookup_distinguishes_tokens_from_queries():
    assert st.get_statistic("p84.5") is not None
    assert st.get_statistic("p101") is None
    assert st.get_statistic("mass.sum") is None
