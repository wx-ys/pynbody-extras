# Plan a simulation analysis

[简体中文](README.zh-CN.md) · [Package map](../../pynbodyext/README.md) · [Stellar bars](bars.md)

Start with [`pynbodyext.disclose()`](disclosure.md) in the installed package for a map of tool
IDs to English summaries. Filter by kind and system, then read one contract, definition or example.
Identify the physical quantity, available data and reference frame. Compare [estimator definitions](bars.md#choose)
when several measurements could answer the question.

```python
from pynbodyext import disclose

filters = disclose(kind="filter")
profiles = disclose(kind="post", system="profile")
flux_definition = disclose("calculator/RadialMassFlux", section="Notes")["content"]
gas_example = disclose("docs/agent/workflows.md", section="gas")["content"]
```

Use these reading suggestions, the [seven worked analyses](workflows.md) or
[five implementation examples](actions.md) to decide whether you need new code.

| Task | Read first |
| --- | --- |
| Inspect data, select particles, set the frame | [AREPO](../arepo.md) · [Filters](../../pynbodyext/filters/README.md) · [Transforms](../../pynbodyext/transforms/README.md) |
| Measure galaxy structure | [Stellar bars](bars.md#choose) · [Shapes and sizes](../../pynbodyext/properties/README.md) |
| Study dynamics | [Rotation, stability, bars](../fields_and_dynamics.md) · [Gravity](../../pynbodyext/gravity/README.md) |
| Trace gas and feedback | [Clouds and transport](../gas_dynamics.md) · [Outflows](../formation_and_feedback.md) |
| Analyse stellar populations | [Formation histories](../formation_and_feedback.md) · [Starlight](../conservative_starlight.md) |
| Follow evolution and environment | [Histories](../gas_and_histories.md) · [Environment](../environments_and_spectra.md) |
| Compare populations | [Matching, stacking and uncertainty](../galaxy_populations.md) |
| Make observations and figures | [Scenes](../../pynbodyext/viz/README.md) · [Panels](../observation_panels.md) |
| Reuse and replay measurements | [Database and studies](../database.md) · [Result stores](../../pynbodyext/calculate/store/README.md) |
| Build a new measurement | [Bin and Post extensions](../../pynbodyext/calculate/bins/README.md) · [Calculator DAG](../../pynbodyext/calculate/README.md) |

## Choose a stellar bar measurement

```python
from pynbodyext import disclose

ring_fields = disclose(kind="derived", axes=("rxy",))
bar = disclose("post/profile.bar", level=2)["details"]
assert {"A2", "angle2"} <= set(bar["requires"])
assert "pattern_speed2" in bar["conditional_requires"]["pattern_speed"]
window = disclose("calculator/DehnenBar", section="Notes")["content"]
```

- For the shape from a profile, check the `rxy` bin boundaries and the `A2` and `angle2` columns.
  The peak-ring rate also requires `pattern_speed2`. Geometry filters check declared constraints.
  For an archive, inspect the actual saved columns and their versions.
- For a `FourierModes` result, verify it has exactly one second harmonic before using
  `bar_structure(data)`. The Dehnen window estimator needs particle positions, masses and
  velocities that cannot be recovered from those columns.
- Check [selection, units and frame](bars.md#inputs). Follow the [worked comparison](bars.md#verify)
  for composition and numerical tests.

For maintainers, see the [API audit](audit.md), [docstring contract](docstrings.md)
and [flat catalogue architecture](../adr/0069-flat-disclosure.md).
