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
| Query bins, fit profiles, find bars or process images | [Examples and plugins](bins/README.md), [Bin1D and BinND](bins/nodes.py), [ImageData](../plot/image/README.md) |
| Trace evaluation order, cache hits or errors | [Runtime](runtime/README.md) |
| Reuse a result or retrieve a saved version | [ResultStore](store/README.md) |
| Compare objects and measurements | [SampleTable](sample.py) or [StudyTable](study/table.py) |

## From recipe to result

- [nodes](nodes/) defines calculators and composition rules. [params/fields.py](params/fields.py) declares parameters and [params/resolution.py](params/resolution.py) resolves their dependencies.
- [runtime/engine.py](runtime/engine.py) evaluates the graph. [diagnostics](diagnostics/) records timings and traces. [result/result.py](result/result.py) exposes the `Result`.
- [result/signature.py](result/signature.py) defines recipe identity and [store/base.py](store/base.py) manages result versions. [display.py](display.py) defines notebook cards and styles.
