"""The galaxy APIs support standard runtime inspection without eager optional imports."""

import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping
from typing import get_args, get_type_hints

import pytest


def test_detached_alignment_annotations_resolve_without_a_database():
    script = """
import sys
from collections.abc import Mapping
from typing import get_args, get_type_hints
from pynbodyext import StudyTable
from pynbodyext.calculate.study.table import SavedResultRef, StudyDefinition, StudyRow
hints = get_type_hints(StudyTable.align_redshift)
assert hints["other"] is StudyTable
assert hints["redshifts"] == hints["other_redshifts"] == Mapping[int, float]
comparison = hints["return"]
match = get_args(get_type_hints(comparison)["matches"])[0]
assert get_type_hints(match)["right"] == tuple[int, int]
assert get_type_hints(comparison.cells)["label"] is str
assert get_type_hints(comparison.columns)["units"] == str | None
assert get_type_hints(StudyTable.where)["return"] is StudyTable
assert get_args(get_type_hints(StudyTable.__iter__)["return"]) == (StudyRow,)
assert get_type_hints(StudyTable.calculations.fget) == get_type_hints(StudyDefinition.calculations.fget)
assert get_type_hints(SavedResultRef)["record_ref"].__name__ == "RecordRef"
assert "sqlalchemy" not in sys.modules
assert "pynbodyext.database" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_batch_annotations_resolve_the_concrete_registered_objects_and_study():
    from pynbodyext import Database
    from pynbodyext.calculate import CalculatorBase
    from pynbodyext.calculate.result.signature import CalculatorSignature
    from pynbodyext.calculate.study.definition import ObjectRef
    from pynbodyext.database.objects import Input
    from pynbodyext.database.study import Study

    hints = get_type_hints(Database.study_batches)
    assert hints["objects"] == Iterable[Input | ObjectRef]
    assert hints["calculations"] == Mapping[str, CalculatorBase | CalculatorSignature | str]
    assert hints["return"] == Iterator[Study]


def test_tree_annotations_resolve_in_a_fresh_plot_only_process():
    script = """
import sys
from collections.abc import Mapping
from typing import get_type_hints
from pynbodyext.plot.merger_tree import MergerTreeLayout, layout_merger_tree, plot_merger_tree
assert 'matplotlib.axes' not in sys.modules
layout = get_type_hints(layout_merger_tree)
assert layout["return"] is MergerTreeLayout
assert get_type_hints(MergerTreeLayout)["positions"] == Mapping[tuple[int, int], tuple[float, int]]
assert 'matplotlib.axes' not in sys.modules
draw = get_type_hints(plot_merger_tree)
from matplotlib.axes import Axes
assert draw["ax"] == Axes | None and draw["return"] is Axes
assert draw["tree"] is layout["tree"]
assert draw["root"] == tuple[int, int] | None
assert not {"matplotlib.pyplot", "sqlalchemy", "pynbodyext.calculate", "pynbodyext.database"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("method", ["gini", "m20"])
def test_morphology_methods_and_functions_resolve_inner_image_types(method):
    from pynbodyext.imaging.image import ImageData, morphology
    from pynbodyext.plot.image import resolve_type_hints

    view = morphology.MorphologyOps
    public = getattr(morphology, method)
    measure = getattr(view, method)
    assert get_type_hints(view)["image"] is ImageData
    assert ImageData in get_args(get_type_hints(public)["data"])
    for entry in (public, measure):
        hints = get_type_hints(entry)
        assert ImageData in get_args(hints["mask"])
        assert hints == resolve_type_hints(entry)


def test_principal_axes_annotations_keep_the_units_array_and_numpy_axes():
    import numpy as np
    from pynbody.array import SimArray

    from pynbodyext.properties import PrincipalAxes

    hints = get_type_hints(PrincipalAxes.process)
    assert hints["value"] is SimArray
    assert hints["return"] == tuple[SimArray, np.ndarray]


def test_calculator_classes_and_generated_constructors_resolve_inherited_fields():
    from typing import Any

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate import CalculatorBase, Param
    from pynbodyext.filters.filt import ValueLike
    from pynbodyext.properties import InertiaTensor, PrincipalAxes, RadialMassFlux

    for cls, name, expected in (
        (InertiaTensor, "mass_field", str),
        (PrincipalAxes, "source", Param[CalculatorBase[Any, Any]]),
        (RadialMassFlux, "rmin", Param[ValueLike]),
    ):
        assert get_type_hints(cls)[name] == expected
        assert get_type_hints(cls.__init__)[name] == expected
        assert get_type_hints(cls.calculate)["sim"] is SimSnap


def test_id_matching_resolves_numpy_only_on_inspection_or_use():
    script = """
import sys
from typing import get_type_hints
from pynbodyext.util.arrays import match_ids
assert "numpy" not in sys.modules
hints = get_type_hints(match_ids)
import numpy as np
from numpy.typing import ArrayLike, NDArray
assert hints["reference"] == hints["query"] == ArrayLike
assert hints["return"] == tuple[NDArray[np.intp], NDArray[np.intp]]
"""
    subprocess.run([sys.executable, "-c", script], check=True)
