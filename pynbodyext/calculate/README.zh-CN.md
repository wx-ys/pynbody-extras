# 计算器与执行图

[English](README.md) · [包导航](../README.zh-CN.md) · [术语与接口](REFERENCE.md) · [维护指引](AGENTS.zh-CN.md)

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
| 为测量选择粒子或参考系 | [筛选](../filters/README.zh-CN.md)、[变换](../transforms/README.zh-CN.md) |
| 新增测量或处理上游结果 | [物理量](../properties/README.zh-CN.md)中的 `PropertyBase` 与 `PostprocessorBase` 用例 |
| 查询分箱、拟合剖面、找棒或处理图像 | [入门与插件示例](bins/README.zh-CN.md)、[Bin1D 与 BinND](bins/nodes.py)、[ImageData](../plot/image/README.zh-CN.md) |
| 查明依赖求值顺序、缓存命中或异常 | [运行时](runtime/README.zh-CN.md) |
| 重用单个结果或按版本回读 | [ResultStore](store/README.zh-CN.md) |
| 比较多个对象和测量 | [SampleTable](sample.py) 或 [StudyTable](study/table.py) |

## 从配方到结果

- [nodes](nodes/) 定义节点和组合规则。[params/fields.py](params/fields.py) 声明参数，[params/resolution.py](params/resolution.py) 解析依赖。
- [runtime/engine.py](runtime/engine.py) 执行依赖图。[diagnostics](diagnostics/) 收集耗时和跟踪信息，[result/result.py](result/result.py) 提供 `Result`。
- [result/signature.py](result/signature.py) 定义配方身份，[store/base.py](store/base.py) 负责结果版本。[display.py](display.py) 定义卡片与显示样式。
