# Choose a measurement by goal and available data

[简体中文](matrices.zh-CN.md) · [Reader](disclosure.md) · [Five actions](actions.md) · [Scientific workflows](workflows.md)

All 68 families expose a `matrix` path. The ordinary family overview still gives
a representative operation. Choose a goal before treating that operation as a match.
Follow the returned paths, including the shared [stellar-bar routes](bars.md).

## Compare inputs

```python
from pynbodyext import disclose

branch = "measure/projection/ppv"
matrix = disclose(branch)["matrix"]
goals = disclose(matrix)["children"]
choices = disclose(branch, goal="spectrum")["children"]
available = disclose(branch, source="particles")["children"]

direct = disclose(branch, goal="spectrum", source="cube")
build = disclose(branch, goal="spectrum", source="particles")
assert direct["details"]["action"] == "measure"
assert build["details"]["action"] == "compose"
assert build["details"]["via"] == ["pynbodyext.properties.PPVCube"]
assert build["details"]["entry"] == direct["details"]["entry"]
wiring = disclose(build["path"], section="Composition", lang="zh-CN")
```

A measured position–position–velocity cube already contains the channel weights.
The particle route first builds that cube. The `cube_plan` route binds an operation
to an unevaluated calculator. These sources have different contracts even though
all three routes concern the same spectrum. A source filter lists alternatives
without choosing the scientific question. Use `next_offset` for further choices.

Read `details.requires` for required input identifiers, `checks` for scientific
prerequisites and `scope` for interpretation and limits. The ordered `via` list
gives upstream components. Follow `how` to connect them, since components can
supply separate arguments. `entry` names the final operation. Each component is a
link to its own signature and documentation. On the selected route `Inputs`
summarizes the starting inputs and checks. `Parameters`, when present, describes
the final operation. `Output` describes the returned value or each yielded chunk.
The API example illustrates the
operation and can use different options from the selected route.

## Report evidence

```python
from pynbodyext import disclose

family = "measure/gas/flows"
route = disclose(family, goal="shell_flux", source="particles", lang="zh-CN")
path = route["path"]
inputs = ["pos", "mass", "rmin", "rmax"]
partial = disclose(path, fields=inputs)
assert partial["assessment"]["missing"] == ["vel"]
assert "frame" in partial["assessment"]["unknown"]
with_velocity = disclose(path, fields=inputs + ["vel"], checks={"frame": False})
assert with_velocity["assessment"]["failed"] == ["frame"]
criteria = route["details"]["checks"]
definition = disclose(path, section="Definition")["content"]
```

`fields` declares available inputs for one route. Include literal field names,
arguments such as radii, and any named products or logical inputs in `requires`.
The names are case-sensitive. Omit `fields` when inventory is unknown. Pass
`[]` only if none are available. Supply `checks` as a mapping from the listed
keys to booleans. Confirm each statement independently, including units, frame
and sample assumptions. A name alone cannot establish these conditions.

| Assessment | Interpretation |
| --- | --- |
| `choose` | Compare available goals or sources, including alternatives for the same quantity. |
| `verify` | `unknown` lists unreported information. Obtain it before proceeding. |
| `blocked` | `missing` gives absent inputs and `failed` gives rejected checks. For an unsupported input type `missing` includes `source`. Inspect the returned alternatives. |
| `ready` | The declared inputs and checks satisfy the listed prerequisites. Independently validate the data and result. |
| `unlisted` | The goal identifier was not found. Verify the spelling and search other branches before inferring a gap. |

For example, after independently verifying that a measured cube meets the
layout requirement, a caller can inspect the operation and its example.

```python
from pynbodyext import disclose

case = disclose("measure/projection/ppv", goal="spectrum", source="cube")
checked = disclose(case["path"], fields=["cube"], checks={"layout": True})
assert checked["assessment"]["status"] == "ready"
api = disclose(checked["details"]["entry"])
example = disclose(checked["path"], section="Example")["content"]
```

The reader never inspects a snapshot, validates an array or executes an
example. Keep evidence on overview calls. Read individual sections separately.
The overview and scientific conditions are bilingual. API text reports its
actual language, usually English.

Use `disclose(matrix, section="Extension")` for the following criteria.

## Extension

1. Resolve missing measurements, prerequisites or ambiguous definitions first.
   A saved column map cannot recover the individual particle velocities for a
   new shell flux. Acquire the missing data or choose a justified alternative.
2. Compare definitions and units. If a dedicated operation fits, stop at
   `measure`. For a different selection, aggregation or order of operations,
   inspect `compose` and the upstream references. Verify compatible geometry,
   weights, coordinates and saved fields.
3. If existing outputs retain all required information but lack the requested
   transformation, inspect `derive`, `registry/derived` and `registry/posts`.
   For example, a custom statistic of saved PPV channels can be a postprocessor.
4. If the definition needs particle information unavailable in any retained
   result, inspect `calculator` only when the original particles and fields
   are actually accessible. Establish a reference calculation and test limits.
5. Consider `native` only with an explicit performance target, a measured
   bottleneck and a validated reference. The external caller owns this decision.

## Maintain the matrix

Update the subject file in `docs/agent/matrices/` with a family, goal identifier,
bilingual title and source alternatives. Pair English and Chinese text in this order.
Every source needs an entry from the family, required input names, check identifiers
with testable descriptions, and a scientific scope. For a composition provide both
`via` and `how`. Short API names resolve within `pynbodyext.properties`. Use qualified
public names elsewhere. Keep the pilot requirements in `bars.json` and the registered
column dependencies. Regenerate the [release resource](disclosure.md#refresh-the-release-resource)
and run the matrix tests. A reviewed matrix describes selected combinations and
cannot represent arbitrary plugin operations.
