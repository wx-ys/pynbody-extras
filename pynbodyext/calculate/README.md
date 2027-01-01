# Calculators and execution graphs

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

Import node bases and `Pipeline` from `pynbodyext.calculate`. Given a loaded snapshot
`sim`, this node sums a field. Both outputs share the same mass measurement.

```python
from pynbodyext.calculate import Pipeline, PropertyBase

@PropertyBase.dataclass
class Total(PropertyBase):
    field: str

    def calculate(self, sim, params=None):
        return sim[self.field].sum()

mass = Total("mass")
measure = Pipeline({"total": mass, "half": mass / 2})
print(measure.dependency_tree)
result = measure.run(sim)
print(result.value, result.execution_tree)
```

Use `result.get("total")` for a named value. To inspect the work behind it,
query the existing graph. A shared dependency appears once in this list.

```python
nodes = result.find("descendants", relative_to=result.root)
for node in nodes:
    print(node.label, node.status, result.observations.of(node))
```

An unobserved node returns `None` from `of`. For a path-by-path traversal,
`ResultQuery.walk_depth_first(result)` from [calculate.result](result/)
includes the root and visits a shared child under each parent.

| Task | Start here |
| --- | --- |
| Choose particles or a reference frame | [Filters](../filters/README.md) and [transforms](../transforms/README.md) |
| Measure a quantity or process a result | `PropertyBase` and `PostprocessorBase` examples in [properties](../properties/README.md) |
| Query bins, fit profiles, find bars or process images | [Examples and plugins](bins/README.md), [Bin1D and BinND](bins/nodes.py), [ImageData](../imaging/README.md) |
| Trace evaluation order, cache hits or errors | [Runtime](runtime/README.md) |
| Reuse a result or retrieve a saved version | [ResultStore](store/README.md) |
| Compare objects and measurements | [SampleTable](sample.py) or [StudyTable](study/table.py) |

## Inspect a recipe or result in a notebook

The rich card previews non-default inputs and the active scope. Expand
**Overview** for cache and dependency information, **Parameters** for all
settings including defaults, and **Signature** for the expression and full hash.
The `not reconstructible` badge means the signature alone cannot rebuild this recipe.
Nested transform chains show their steps in declaration order. The dependency tree
keeps the original grouping, so its direct child count can differ from the step count.

Results show the status and a short value preview. Larger arrays show their
shape, dtype and available units. Expand **Named values** to inspect outputs.
Collected errors open automatically. Select a node to see its traceback.
The `from store` badge marks a read from storage. A version ID also appears on
a freshly saved result. Use `result.store_ref` to retrieve the exact version.
For the measured data use `result.value` or `result.get("total")`.

Large graphs automatically switch to a **summary**. The card lists reports
under **on demand**. In a new cell, evaluate just the attribute you need,
such as `calc.dependency_tree`, `result.execution_tree`, `result.performance`
or `result.named_values`. For the recipe expression use `calc.to_signature().pretty()`.
These requests use the existing objects without running the calculation again.
For a smaller view of a run, try `result.report_node_tree(max_depth=2, max_children=8)`.

The summary omits the report bodies from the notebook file. To include them
for offline reading, display the object inside a temporary override.

```python
from IPython.display import display as show
from pynbodyext.calculate import display

with display.repr_style("rich", details="full"):
    show(result)
```

Use `details="summary"` to skip details even for small graphs. The default
`"auto"` mode estimates expansion before formatting. Very deep or widely
shared recipes can still be expensive to display in full. A summary skips
signature checks, so use `calc.to_signature().constructible` to check replay.

When publishing a notebook to GitHub, use `with display.repr_style("simple"):`
after `from pynbodyext.calculate import display`. This style lists report
attributes such as `result.execution_tree` for separate inspection.

## Pass a value or a recipe to a calculator

Suppose a property declares `value: Param[object]` and reads `params["value"]`
in `calculate`. The default resolver evaluates a calculator or callable supplied
directly as the argument. It leaves the contents of ordinary containers intact.

| Argument | Value seen by the property |
| --- | --- |
| `mass` from the example above | The measured total mass |
| `[mass]` | A list containing the calculator itself |
| `{"inputs": (mass, callback)}` | The same nested calculator and callable, both unevaluated |

Dependency discovery follows mapping values, lists and tuples. The recipe
signature also records nested values, so replacing a nested mass calculation
with a temperature calculation changes the signature. Seeing a dependency
in the graph does not imply that the resolver will run it. If an operation
needs measured values for individual entries, its provider must explicitly
resolve them. See the [parameter resolver](params/resolution.py).

## Find operations for a measured value

Each host discovers its own [scientific operations](../extensions/README.md) on first use.
For example, an image created from pixels supports `image.post` directly.

```python
from math import isclose
from pynbodyext.imaging.image import as_image

image = as_image([[1., 2.]])
assert isclose(image.post.gini(), 1 / 3)

from pynbodyext.calculate import Post
assert "covering_fraction" in Post.for_family("field")
```

Use `Post.qualified()` for the complete catalogue, including both `image.smooth` and
`volume.smooth`. `Post.available()` uses short names for unique operations and qualified names for collisions.
Import an independent particle measurement or single-source calculator explicitly from
its documented module. For external calculators and operations, import the defining
module in every process that runs or replays the recipe.

## Compare masses across snapshots

Use `SampleTable` for loaded snapshots with mass units. The same calculator can
measure each snapshot in its native units. Choose one target before comparing
the numbers. A column with mixed units requires an explicit target.

```python
from pynbodyext.calculate import SampleTable
from pynbodyext.properties import ParamSum

sample = SampleTable({"M": ParamSum("mass")}).compute([sim])
masses = sample.column("M", units="Msol")
rows = sample.to_records(units={"M": "Msol"})
```

Pass the same mapping to `to_dataframe` when using pandas. Masked scalar
measurements appear as NaN in numeric sample columns and `None` in records.
Use a [Database study](../../docs/database.md) to pin versions and inspect each
cell's status. Its `table.column("M", units="Msol")` preserves the mask even
when the calculation succeeded. A measured NaN remains unmasked.

Use `sample.missing()` to find unmeasured or failed cells. A successful `None`
stays in the table with its original receipt when `sample.fill_from_store()`
looks for missing values. Use `sample.add(sim, reuse=False)` to recompute the row.

Convert quantities that depend on `a` or `h` while each snapshot is attached.
A detached table stores units but may lack the corresponding conversion context.
For offline comparisons, save a measurement already converted to physical units.

Loading only selected particles with `take=` gives the root and its views
session identities. For persistent reuse, register a logical snapshot with a
dedicated loader that reproduces the same particles in the same order. If a
previous version cached a partial result under a complete file's path, rerun
the affected measurements on the complete snapshot with `mode="refresh"`
for Database or `reuse=False` for a result store.

## Change a measurement

Create a new calculator when changing a field, filter or other signed parameter.
For example, use `SampleTable({"M": ParamSum("mass"), "X": ParamSum("x")})`.
The two columns have independent units. Editing a calculator in place can leave
its original key attached to a different measurement. Live lookups reject that
change, even on a cache hit. This also applies to nested dependencies.

For historical comparisons, keep the original `calc.to_signature()` before
making changes. You can register that signature with `SignatureCatalog.add`
and read a previously pinned result. If you suspect an old column or cached
result was misidentified, rebuild the recipe and recompute on the same input.
The [runtime guide](runtime/README.md) explains how to force a refresh.

The signature owns a read-only snapshot, including its nested lists and
dictionaries. Use an export for editable storage or inspection.

```python
from pynbodyext.calculate import CalculatorSignature
from pynbodyext.properties import ParamSum

original = ParamSum("mass").to_signature()
record = original.as_dict(full=True)
restored = CalculatorSignature.from_dict(record)
assert restored.same_identity(original)
```

Changing `record` cannot change either snapshot. To change a centring
aperture or restoration policy, construct a new transform with
`measure_with(...)` or `revert(...)` instead of assigning fields on a
signed transform. Shared subexpressions are encoded once within a signing
operation. Each output keeps its diagnostic path. A new execution checks
live inputs again, including between calls in a batch.

## From recipe to result

- [nodes](nodes/) defines calculators and composition rules. [params/fields.py](params/fields.py) declares parameters and [params/resolution.py](params/resolution.py) resolves their dependencies.
- [runtime/engine.py](runtime/engine.py) evaluates the graph. [diagnostics](diagnostics/) records timings and traces. [result/result.py](result/result.py) exposes the `Result`.
- [result/signature.py](result/signature.py) defines recipe identity and [store/base.py](store/base.py) manages result versions. [display.py](display.py) defines notebook cards and styles.
