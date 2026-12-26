"""Shared calculator test builders."""

from __future__ import annotations

import numpy as np
import pytest
import pynbody

from pynbodyext.calculate import FilterBase, InMemoryResultStore, Param, Pipeline, PropertyBase


class PersistentMemoryStore(InMemoryResultStore):
    """Apply persistent-store admission checks without a database."""

    persistent = True


def radial_grid():
    from pynbodyext.calculate import Bin1D

    sim = pynbody.new(dm=6)
    sim["r"] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    sim["mass"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    return Bin1D("r", vmin=0, vmax=6, nbins=3)(sim)


def star_particles():
    from pynbody.array import SimArray

    sim = pynbody.new(star=3)
    sim["pos"] = SimArray([[0.2, 0, 0], [0.5, 0, 0], [1.5, 0, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    sim["smooth"] = SimArray([0.3, 0.3, 0.3], "kpc")
    return sim


def portable(value):
    from pynbodyext.calculate import ValueCodec

    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def make_sim() -> pynbody.SimSnap:
    """Return a 6-particle snapshot with ``mass``, ``temp`` and ``r`` fields."""
    sim = pynbody.new(6)
    sim["mass"] = np.arange(6.0)
    sim["temp"] = np.arange(6.0) * 10.0
    sim["r"] = np.arange(6.0)
    return sim


@PropertyBase.dataclass
class MassSum(PropertyBase[float]):
    """Sum of the ``mass`` field."""

    def calculate(self, sim, params=None) -> float:
        return float(sim["mass"].sum())


@FilterBase.dataclass
class RBelow(FilterBase):
    """A boolean mask selecting particles with ``r`` below ``radius``."""

    radius: Param[float] = Param(field_name="r")

    def calculate(self, sim, params=None) -> np.typing.NDArray[np.bool_]:
        return sim["r"] < self.radius


@PropertyBase.dataclass
class TempMean(PropertyBase[float]):
    """Mean of the ``temp`` field."""

    def calculate(self, sim, params=None) -> float:
        return float(sim["temp"].mean())


class OpaqueProperty(PropertyBase[float]):
    """A hand-written node with no declared identity (the ``generic`` signature kind).

    Neither a dataclass nor a ``signature_payload`` override, so its signature can
    only tell it apart from other nodes by the object itself: not constructible,
    and not stable across sessions.
    """

    def calculate(self, sim, params=None) -> float:
        return 0.0


def make_pipeline(root_name: str = "p") -> Pipeline:
    """Return a two-output pipeline (``m`` = mass sum, ``t`` = temp mean)."""
    shared = RBelow(5.0)
    return Pipeline(
        {"m": MassSum().filter(shared), "t": TempMean().filter(shared)},
        name=root_name,
    )


def kind_samples() -> list[object]:
    """One calculator per node kind the signature encoder can emit.

    Shared by the node-kind dispatch test and the signature round-trip test, so a
    new kind is added here once and both learn about it.
    """
    from pynbodyext.calculate import CombinedCalculator, LambdaProperty, TransformChain
    from pynbodyext.calculate.nodes.expr import as_property
    from pynbodyext.filters import FamilyFilter, Sphere
    from pynbodyext.transforms import ShiftPosTo, WrapBox

    return [
        MassSum(),  # dataclass
        MassSum() * 2,  # op_property
        MassSum() ** 0,  # constant_property
        ~(Sphere("30 kpc") & FamilyFilter("star")),  # filter_op
        MassSum().filter(Sphere("30 kpc")),  # scoped
        LambdaProperty(lambda sim: 1.0),  # lambda_property
        as_property(WrapBox()),  # calculator_value_property
        TransformChain(WrapBox(), ShiftPosTo("ssc")),  # transform_chain
        CombinedCalculator(MassSum(), MassSum()),  # combined
        make_pipeline(),  # pipeline
        OpaqueProperty(),  # generic
    ]


@pytest.fixture(name="registry")
def signature_registry():
    """Restore the signature-name registry after a test that declares classes."""
    from pynbodyext.calculate import interfaces

    saved = dict(interfaces._SIGNATURE_TYPES)
    yield interfaces._SIGNATURE_TYPES
    interfaces._SIGNATURE_TYPES.clear()
    interfaces._SIGNATURE_TYPES.update(saved)
