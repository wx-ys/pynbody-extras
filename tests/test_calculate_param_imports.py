"""Exercise parameter declarations with the interpreter's native annotation semantics."""

import dataclasses
import inspect


def test_projected_kinematics_keeps_dynamic_and_static_fields():
    from pynbodyext.calculate.params.fields import collect_param_specs
    from pynbodyext.extensions.properties.kinematics import ProjectedKinematics

    fields = {item.name: item for item in dataclasses.fields(ProjectedKinematics)}
    specs = {spec.name: spec for spec in collect_param_specs(ProjectedKinematics)}
    assert fields["bins"].default is dataclasses.MISSING
    assert specs["bins"].kind == "dynamic"
    assert fields["weight_field"].default == "mass"
    assert fields["weight_field"].kw_only
    assert specs["weight_field"].kind == "static"
    assert specs["systemic_velocity"].target_units is not None
    assert repr(fields["systemic_velocity"]).startswith("Param(")


def test_role_and_subclass_keep_native_annotations():
    from pynbodyext.calculate import Param, TransformBase

    class Role(TransformBase):
        enabled: bool = Param.static(default=True, kw_only=True)

    @Role.dataclass
    class Offset(Role):
        distance: Param[float] = Param(field_name="pos")

        def build_handle(self, sim, target, params=None):
            raise NotImplementedError

    parameters = inspect.signature(Offset).parameters
    assert parameters["distance"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["distance"].annotation == Param[float]
    assert parameters["enabled"].annotation is bool
    assert parameters["enabled"].kind is inspect.Parameter.KEYWORD_ONLY
    assert Offset(2.0, enabled=False).enabled is False
    assert "distance" not in Role.__annotations__
