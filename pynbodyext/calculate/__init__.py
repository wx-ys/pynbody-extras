"""Core calculator framework for composable pynbody analyses.

The :mod:`pynbodyext.calculate` package implements the execution model
behind calculator graphs. A calculator graph is a directed acyclic graph of
nodes that read values, build masks, apply temporary mutations, or evaluate
several outputs in one shared run.

The framework provides these common node roles:

- :class:`PropertyBase` for read-only derived values
- :class:`PostprocessorBase` for processing one upstream calculator value
- :class:`FilterBase` for boolean masks and scoped selection
- :class:`TransformBase` for temporary mutations
- :class:`Pipeline` for grouped multi-output evaluation

A single run evaluates shared dependencies once, records provenance, trace,
cache, and performance diagnostics, and returns a :class:`Result`.

Where Most Users Should Start
-----------------------------
Most users only need:

- :class:`PropertyBase`
- :class:`FilterBase`
- :class:`TransformBase`
- :class:`Pipeline`
- :class:`RunOptions`
- :class:`Result`

Choosing A Base Class
---------------------
Choose the narrowest base class that matches the node.

For value-consuming calculations, subclass :class:`PostprocessorBase`, decorate
with its ``dataclass`` helper, and implement ``process(value)``. Its inherited
keyword-only ``source`` is a Calculator; other configuration is static, accessed
through ``self``. ``ScaleValues(factor=2.0, source=upstream)`` uses the same
property runtime and DAG, preserving the source value and units.

1. Use :class:`PropertyBase` for a read-only derived value.
2. Use :class:`FilterBase` for a boolean mask.
3. Use :class:`TransformBase` for a temporary mutation.
4. If none of those fit, but the node still follows the standard runtime
   lifecycle, subclass :class:`RuntimeCalculatorBase`.
5. Only subclass :class:`CalculatorBase` directly when you need to implement
   :meth:`CalculatorBase.execute` yourself.

This matches the framework structure itself:
:class:`PropertyBase`, :class:`FilterBase`, and :class:`TransformBase` all
build on top of :class:`RuntimeCalculatorBase`, while
:class:`CalculatorBase` is the lowest-level escape hatch.

Package Layout
--------------
The implementation is organized into layers that are also an *import order*: each may
import from the ones below it, never from above.  :mod:`.interfaces` states the order
(and holds the seams that keep it acyclic) and ``tests/test_layering_contract.py``
checks every run-time import against it.

- :mod:`.nodes` contains calculator node authoring primitives and roles:
    :mod:`.nodes.base`, :mod:`.nodes.runtime_base`, :mod:`.nodes.properties`,
    :mod:`.nodes.filters`, :mod:`.nodes.transforms`, :mod:`.nodes.pipeline`,
    and :mod:`.nodes.expr`.
- :mod:`.params` contains declarative parameter support:
    :mod:`.params.fields` and :mod:`.nodes.declarative`, and
    :mod:`.params.resolution`.
- :mod:`.runtime` contains execution mechanics:
    :mod:`.runtime.engine`, :mod:`.runtime.context`, :mod:`.runtime.input`,
    :mod:`.runtime.options`, :mod:`.runtime.runtime`, :mod:`.runtime.cache`,
    :mod:`.runtime.scopes`, and :mod:`.runtime.progress`.
- :mod:`.result` contains finished run models, signatures, enums, and
    exceptions: :mod:`.result.result`, :mod:`.result.signature`,
    :mod:`.result.enums`, and :mod:`.result.exceptions`.
- :mod:`.diagnostics` contains :mod:`.diagnostics.trace`,
    :mod:`.diagnostics.perf`, and :mod:`.diagnostics.observer`.
- :mod:`.display` stays independent for shared text, HTML, and mime rendering.

Quick Start
-----------
Define a simple property calculator in the same dataclass style used by the
user-facing property modules::

    from pynbodyext.calculate import PropertyBase


    @PropertyBase.dataclass
    class StellarMass(PropertyBase[float]):
        def calculate(self, sim, params=None):
            return float(sim["mass"].sum())


    result = StellarMass().run(sim)
    print(result.value)

Scope one calculator with a filter in the same style used by
:mod:`pynbodyext.filters`::

    import numpy as np

    from pynbodyext.calculate import FilterBase, PropertyBase


    @FilterBase.dataclass
    class TemperatureAbove(FilterBase):
        threshold: float

        def calculate(self, sim, params=None):
            return sim["temp"] > self.threshold


    @PropertyBase.dataclass
    class MeanTemperature(PropertyBase[float]):
        def calculate(self, sim, params=None):
            return float(np.asarray(sim["temp"]).mean())


    result = MeanTemperature().filter(TemperatureAbove(1.0e5)).run(sim)
    print(result.value)

Apply a temporary transform in the same style used by
:mod:`pynbodyext.transforms`::

    from pynbodyext.calculate import PropertyBase, TransformBase


    @TransformBase.dataclass
    class XShift(TransformBase[dict[str, object]]):
        dx: float

        def build_handle(self, sim, target, params=None):
            original = target["x"].copy()
            target["x"] = target["x"] + self.dx
            return {"target": target, "original_x": original}

        def cleanup(self, ctx, handle):
            handle["target"]["x"] = handle["original_x"]

        def is_revertible(self, handle):
            return True


    @PropertyBase.dataclass
    class XMean(PropertyBase[float]):
        def calculate(self, sim, params=None):
            return float(sim["x"].mean())


    result = XMean().transform(XShift(1.0)).run(sim)
    print(result.value)

Evaluate several outputs in one run::

    from pynbodyext.calculate import Pipeline

    pipe = Pipeline(
        {"mass": StellarMass(), "hot_temp": MeanTemperature().filter(TemperatureAbove(1.0e5))}, name="basic_summary"
    )

    result = pipe.run(sim, progress="phase")
    print(result.value["mass"])
    print(result.get("hot_temp"))
    print(result.reports["trace_tree"])

Result Surface
--------------
Every run returns a :class:`Result`. The most commonly used parts are:

- ``result.value`` for the public root value
- ``result.get(name)`` for named outputs
- ``result.perf_summary`` for aggregate performance counters
- ``result.reports`` for trace, cache, and performance reports
- ``result.diagnostics`` for raw debugging payloads

Notes
-----
This package root is an index and import surface. Detailed authoring examples
live in the role-specific submodules, while execution and debugging details
live in the runtime-oriented submodules.

When writing new calculators, prefer the style already used in
:mod:`pynbodyext.properties`, :mod:`pynbodyext.filters`, and
:mod:`pynbodyext.transforms`: dataclass-based definitions, :class:`Param`
fields where needed, and the narrowest role-specific hook.
"""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import CALCULATE as _CALCULATE
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from pynbodyext.extensions.field_posts.coverage import ColumnCoverage as ColumnCoverage
    from pynbodyext.extensions.image_posts.kinemetry import Kinemetry as Kinemetry
    from pynbodyext.extensions.image_posts.morphology import FitIsophotes as FitIsophotes, Isophote as Isophote
    from pynbodyext.extensions.image_posts.photometry import PhotometricDecomposition as PhotometricDecomposition
    from pynbodyext.extensions.image_posts.transforms import Noise as Noise, Smooth as Smooth
    from pynbodyext.extensions.posts.conditional import Conditional as Conditional
    from pynbodyext.extensions.posts.kinematics import KinematicsPost as KinematicsPost
    from pynbodyext.extensions.posts.photometry import (
        JointPhotometry as JointPhotometry,
        PhotometricCalibration as PhotometricCalibration,
    )
    from pynbodyext.extensions.profile_posts.stellar import (
        AbundanceGradient as AbundanceGradient,
        SpinAngle as SpinAngle,
    )
    from pynbodyext.extensions.volume_posts.projections import (
        VolumeProjection as VolumeProjection,
        VolumeSlice as VolumeSlice,
    )
    from pynbodyext.extensions.volume_posts.transforms import (
        VolumeGradient as VolumeGradient,
        VolumeSmooth as VolumeSmooth,
    )

    from .bins import (
        M20 as M20,
        PSF as PSF,
        Bin1D as Bin1D,
        Bin1DResult as Bin1DResult,
        Bin2D as Bin2D,
        Bin2DResult as Bin2DResult,
        Bin3D as Bin3D,
        Bin3DResult as Bin3DResult,
        BinAxis as BinAxis,
        BinND as BinND,
        BinNDResult as BinNDResult,
        BinParticlesAccessor as BinParticlesAccessor,
        BinQuery as BinQuery,
        BinsArray as BinsArray,
        Clumps as Clumps,
        Field1D as Field1D,
        Field2D as Field2D,
        Field3D as Field3D,
        Fit as Fit,
        FitResult as FitResult,
        Gini as Gini,
        ImageClumps as ImageClumps,
        ImagePost as ImagePost,
        ImageTransform as ImageTransform,
        PeakBar as PeakBar,
        PeakBarResult as PeakBarResult,
        PreparedSPH as PreparedSPH,
        ProfileData as ProfileData,
        ProfilePost as ProfilePost,
        SavedBins as SavedBins,
        SubBinNDResult as SubBinNDResult,
        derived as derived,
        has_axes as has_axes,
        has_axis as has_axis,
        per_bin as per_bin,
        prepare_sph as prepare_sph,
        register_bin_algorithm as register_bin_algorithm,
        statistic as statistic,
    )
    from .bins.images import ImagePlan as ImagePlan, ProjectionImage as ProjectionImage
    from .bins.kinematics import KinematicsResult as KinematicsResult
    from .bins.nodes import CurveJob as CurveJob, FieldJob as FieldJob, MapJob as MapJob
    from .bins.observations import (
        Observation as Observation,
        ObservationPlan as ObservationPlan,
        RenderPlan as RenderPlan,
        View as View,
        view as view,
    )
    from .bins.profiles import AbundanceGradientResult as AbundanceGradientResult, ProfilePlan as ProfilePlan
    from .bins.science import query_factory as query_factory
    from .bins.volumes import (
        VolumeData as VolumeData,
        VolumePlan as VolumePlan,
        VolumePost as VolumePost,
        VolumeTransform as VolumeTransform,
        VoronoiProjection as VoronoiProjection,
    )
    from .bins.voronoi import VoronoiData as VoronoiData
    from .diagnostics.observer import AccessEvent as AccessEvent, AccessObservation as AccessObservation
    from .diagnostics.perf import PerfCollector as PerfCollector
    from .diagnostics.trace import TraceCollector as TraceCollector, TraceEvent as TraceEvent
    from .display import (
        get_repr_style as get_repr_style,
        repr_style as repr_style,
        reset_repr_style as reset_repr_style,
        set_repr_style as set_repr_style,
    )
    from .nodes.base import CalculatorBase as CalculatorBase, CombinedCalculator as CombinedCalculator
    from .nodes.declarative import dataclass_calc as dataclass_calc
    from .nodes.expr import (
        ConstantProperty as ConstantProperty,
        LambdaProperty as LambdaProperty,
        OpProperty as OpProperty,
    )
    from .nodes.filters import (
        AndFilter as AndFilter,
        FilterBase as FilterBase,
        NotFilter as NotFilter,
        OrFilter as OrFilter,
    )
    from .nodes.pipeline import Pipeline as Pipeline
    from .nodes.post import BoundPost as BoundPost, Post as Post
    from .nodes.postprocessors import PostprocessorBase as PostprocessorBase
    from .nodes.properties import PropertyBase as PropertyBase
    from .nodes.runtime_base import RuntimeCalculatorBase as RuntimeCalculatorBase
    from .nodes.transforms import (
        TransformBase as TransformBase,
        TransformChain as TransformChain,
        TransformPlan as TransformPlan,
        TransformStep as TransformStep,
        chain_transforms as chain_transforms,
    )
    from .params import (
        DynamicParamSpec as DynamicParamSpec,
        dynamic_value_dependencies as dynamic_value_dependencies,
        dynamic_value_signature as dynamic_value_signature,
        resolve_dynamic_value as resolve_dynamic_value,
    )
    from .params.fields import (
        Param as Param,
        ParamSpec as ParamSpec,
        ParamView as ParamView,
        collect_param_specs as collect_param_specs,
    )
    from .result.enums import (
        BuiltinKinds as BuiltinKinds,
        CachePolicy as CachePolicy,
        EffectPolicy as EffectPolicy,
        ErrorPolicy as ErrorPolicy,
        NodeKind as NodeKind,
        NodeStatus as NodeStatus,
        RecordPolicy as RecordPolicy,
        RevertPolicy as RevertPolicy,
        normalize_error_policy as normalize_error_policy,
        normalize_kind as normalize_kind,
        normalize_revert_policy as normalize_revert_policy,
    )
    from .result.exceptions import CalculatorError as CalculatorError, CycleError as CycleError
    from .result.result import (
        ErrorInfo as ErrorInfo,
        PerfSummary as PerfSummary,
        PhaseRecord as PhaseRecord,
        ProvenanceInfo as ProvenanceInfo,
        Result as Result,
        ResultNode as ResultNode,
        ValueSummary as ValueSummary,
    )
    from .result.signature import (
        CalculatorSignature as CalculatorSignature,
        calculator_from_signature as calculator_from_signature,
        calculator_to_signature as calculator_to_signature,
    )
    from .runtime import CalcRuntime as CalcRuntime, TransformRuntime as TransformRuntime
    from .runtime.cache import CacheEvent as CacheEvent, ExecutionValue as ExecutionValue, RuntimeCache as RuntimeCache
    from .runtime.context import (
        ExecutionContext as ExecutionContext,
        LogEvent as LogEvent,
        resolve_value as resolve_value,
    )
    from .runtime.engine import EvalEngine as EvalEngine
    from .runtime.input import FilterResult as FilterResult, NodeInput as NodeInput, TransformResult as TransformResult
    from .runtime.logical_identity import (
        ConfiguredSnapshotIdentity as ConfiguredSnapshotIdentity,
        LogicalSnapshotIdentity as LogicalSnapshotIdentity,
    )
    from .runtime.options import RunOptions as RunOptions
    from .runtime.progress import NullProgressSink as NullProgressSink, ProgressSink as ProgressSink
    from .runtime.scopes import Scope as Scope, ScopeSpec as ScopeSpec, TransformScope as TransformScope
    from .runtime.sim_identity import (
        id_based_sim_identity as id_based_sim_identity,
        snapshot_identity as snapshot_identity,
    )
    from .sample import SampleRow as SampleRow, SampleTable as SampleTable
    from .store import (
        CatalogEntry as CatalogEntry,
        InMemoryResultStore as InMemoryResultStore,
        RecordRef as RecordRef,
        ResultRecord as ResultRecord,
        ResultStore as ResultStore,
        SignatureCatalog as SignatureCatalog,
        ValueCodec as ValueCodec,
        compute_calculator_key as compute_calculator_key,
    )
    from .store.measurements import Measurement as Measurement


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _CALCULATE, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _CALCULATE.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_CALCULATE)
