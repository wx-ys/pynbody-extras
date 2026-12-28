# TASK-0013 · 精简测量查询并复用可选原生扩展探测

[English](en.md) · [议题 #108](https://github.com/wx-ys/pynbody-extras/issues/108) · [验证记录](handoff.md)

## 范围

沿测量到读取结果的路径检查私有实现、兼容逻辑和扩展接口。保留公开导入、配方、列标签、历史插值、有符号加总、数据格式及可选依赖。维持现有依赖方向和执行引擎。

## 验收

- [x] 对照首次单查、批量查询、显式调用和缓存命中。粒子与直接射线查询统一处理缺测权重，归一化测量仍拒绝有限负权。
- [x] 由既有分箱查询服务协调批量请求。保留选择范围、输出顺序、合批和扩展接口。核查引用和行为覆盖后再移除私有路径。
- [x] 共用一个延迟查找原生内核的入口。覆盖缺失扩展、旧版本和可用内核，并保留执行错误。
- [x] 每次读取只解析一次已存签名，保留完整的身份和损坏检查。覆盖内存和 SQLite。
- [x] 为初学者和扩展作者分别提供简短入口。区分已完成的改动和需评审的提议。

## 决策与验证

遵循 [ADR-033](../../adr/0033-bin-measurements-and-posts.md) 和[加权查询约定](../../adr/0054-weighted-query-contract.md)。各信任边界独立校验。在既有模块内复用实现，不增加注册表、公开门面或进程级缓存。计算层改动提交人工评审。运行专项回归、依赖测试、Makefile 检查和全量测试。

## 结果

[PR #109](https://github.com/wx-ys/pynbody-extras/pull/109) 已合并至 `c1e2ccc`。四项评审发现由 [TASK-0014](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0014/zh-CN.md) 跟进。

| 范围 | 已实施 | 保留的约定 |
| --- | --- | --- |
| [实时分箱](../../../pynbodyext/calculate/bins/query.py) | 查询服务负责合批、粒子选择范围及共享几何。默认注册表在每次请求中对同一选择只检查一次可用性。 | 请求顺序、自定义解析与作用域、密度依赖、缓存别名和回放列名。 |
| [结果接口](../../../pynbodyext/calculate/bins/result.py) | 批量和显式标量查询保留与索引相同的维度类型。[入门示例](../../../README.zh-CN.md#第一次分箱)可在内存中运行。[查询指南](../../../pynbodyext/calculate/bins/README.zh-CN.md)链接到带版本的扩展示例。 | 原有调用方式继续有效，包括 `queries.explicit` 的位置参数。向量值回调仍能返回一般数组。 |
| [权重](../../../pynbodyext/util/arrays.py) | 共用有限负权判断，遵守粒子选择范围。 | 首次查询分位数和直接追踪射线时，`-inf` 等缺测权重不再引发错误。归一化查询仍拒绝有限负权，无权重射线积分独立计算。 |
| [可选内核](../../../pynbodyext/util/deps.py) | 统一处理未安装扩展和缺少某项功能的情况。 | 精度、输出缓冲、缓存和回退算法仍由调用方决定，内核运行异常继续传递。 |
| [结果存储](../../../pynbodyext/calculate/store/base.py) | 一次读取内随记录传递已验证的签名。 | 校验键及完整载荷身份。下次读取重新验证，调用方传入的文本独立解析。自定义记录仍使用自己的转换方法。 |

旧的私有 CSR 视图已无调用方，[粒子访问器](../../../pynbodyext/calculate/bins/accessors.py)直接读取索引数组。删除闲置的转发方法和私有注册表别名。执行引擎直接调用 [ValueRecorder](../../../pynbodyext/calculate/runtime/_record.py) 管理缓存和记录，保留外部使用的 `summarize_value` 入口。

## 兼容性决策

- 保留已弃用的解析器、旧式派生字段装饰器、粒子分位数的历史插值算法和显式选择的上游 SPH 采样。它们仍有调用方或不同的数值含义。新代码可使用[带版本的扩展接口](../../../pynbodyext/calculate/bins/README.zh-CN.md#增加一个量或后处理)。
- 保留持久化配方名、SampleTable v1 读取、旧场文件读取及旧版 PPV 内核的输入精度转换。移除前需有对应的历史样本与迁移方案。
- 仅按名称搜索会漏掉 `WrapTransformation._unapply_to_snapshot`。pynbody 撤销变换时调用该钩子，见[回退测试](../../../tests/test_transforms_wrap.py)。

## 后续决定

[TASK-0014](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0014/zh-CN.md) 已在 PR #111 中处理以下四项问题。下文记录修改前的行为。

1. **选区体积。** [Cuboid.volume](../../../pynbodyext/filters/filt.py) 自行推导省略的角坐标。`Cuboid(-1).volume()` 抛出 `TypeError`，`Cuboid(-1, -2, -3).volume()` 把体积为 48 的长方体算成 −48。建议复用选择器的默认值，明确周期盒与非周期情形下上下界逆序的含义，先测试物理单位和跨边界选区。
2. **旧扩展重名。** 用 `BinNDResult.derived` 注册 `mass.mean` 会改变查询说明，执行时仍走内置均值。需决定注册时如何警告或拒绝重名，并保留已存版本的回放能力。带版本的装饰器已拒绝含点号的名称。
3. **参数校验。** [径向测量](https://github.com/wx-ys/pynbody-extras/blob/c1e2ccc5655f245e1fa7f8505570577a205a30d5/pynbodyext/calculate/bins/_radial.py)将 `np.timedelta64(2, "s")` 视为整数，[事件分析](https://github.com/wx-ys/pynbody-extras/blob/c1e2ccc5655f245e1fa7f8505570577a205a30d5/pynbodyext/properties/events.py)会拒绝它。建议核对整数转换、下限、报错文字和配方签名，再将整数判定下沉到共用工具层。
4. **SQL 历史查询。** [SQL 结果列表](../../../pynbodyext/sql/store.py)会先读入完整记录，再提取引用。应先测量长版本历史的峰值内存，再考虑共享按序迭代器。两个后端都需保留损坏检查和一致的读快照。
