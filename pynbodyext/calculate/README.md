# 计算器与执行图

[包导航](../README.md) · [术语与接口](REFERENCE.md) · [维护指引](AGENTS.md)

从 `pynbodyext.calculate` 导入节点基类和 `Pipeline`。给定已加载的快照
`sim`，下面的自定义节点按指定字段求和。两个输出共用同一个质量测量。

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

| 目的 | 从这里开始 |
| --- | --- |
| 为测量选择粒子或参考系 | [筛选](../filters/README.md)、[变换](../transforms/README.md) |
| 新增测量或处理上游结果 | [物理量](../properties/README.md)中的 `PropertyBase` 与 `PostprocessorBase` 用例 |
| 查询分箱、拟合剖面、找棒或处理图像 | [入门与插件示例](bins/README.md)、[Bin1D 与 BinND](bins/nodes.py)、[ImageData](../plot/image/README.md) |
| 查明依赖求值顺序、缓存命中或异常 | [运行时](runtime/README.md) |
| 重用单个结果或按版本回读 | [ResultStore](store/README.md) |
| 比较多个对象和测量 | [SampleTable](sample.py) 或 [StudyTable](study/table.py) |
