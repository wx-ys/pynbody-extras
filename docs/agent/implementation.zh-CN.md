# 按接口角色扩展 API

[English](implementation.md) · [分析指南](README.zh-CN.md) · [科学文档字符串](docstrings.zh-CN.md)

按 API 的角色选择对应小节。添加操作之前，先核对已有接口的输入、单位和示例。

## measurement

新增粒子测量时，参考 `pynbodyext.properties` 中的 `ParamSum`，在用
`@PropertyBase.dataclass` 装饰的子类中实现 `calculate(self, sim, params=None)`。
用 `Param` 声明动态输入，从 `params` 读取解析后的值。
用小规模参考计算检验所选粒子视图、物理单位换算和空选集的处理。

## postprocessor

使用 `@PostprocessorBase.dataclass`，只需实现科学计算方法 `process(self, value)`。
继承的仅限关键字参数 `source` 接受一个计算器，并将其公开值连同原单位传给该方法。
其他配置保持静态，多个输入可用具名 `Pipeline` 组合，例如向 `SurfaceFlux` 提供
`surface`、`velocity` 和可选的 `density`。

## post

参考 `PPVSpectrum` 实现可复用的 `Post`，用冻结的数据类保存静态配置，并实现
`process(self, value)`。比较 `op.apply(measured_value)` 与 `op(source_calculator)(sim)`
的结果。回放时需要由定义模块注册相同的操作标识和版本。

## filter

实现 `FilterBase.calculate` 时，为当前视图中的每个粒子返回一个布尔值。
用 `&`、`|`、`~` 组合筛选条件，再将表达式传给 `calc.filter(...)`。
只有交集能保留明确的 `FamilyFilter` 粒子族约束，因此在
[选集测试](../../tests/test_selection_observations.py)中应同时检查掩膜和结果视图。

## transform

参考 `ShiftPosTo`，在 `build_handle(sim, target, params)` 中返回可撤销的变换句柄。
将变换施加到 `target`，它可能与解析参数所用的粒子视图不同。
在[管线作用域测试](../../tests/test_pipeline_branch_scopes.py)中验证执行成功和失败后的恢复行为。
显式指定 `RevertPolicy.NEVER` 会保留变换。

## function

对已保存的数组做计算时，参考 `ppv_spectrum`，将数值逻辑写成可独立测试的函数。
直接检验轴顺序、单位和边界情况。如果计算图也需要此操作，可在 `Post` 中调用同一函数。

## method

扩展继承方法前，先核对调用对象和定义该方法的类。
对于计算器，`calc.run(sim)` 返回 `Result`，`calc(sim)` 默认返回公开值。
在[计算器契约测试](../../tests/test_calculate_contract.py)中通过公开对象调用该方法。

## property

在所属对象上直接读取属性，无需加括号。例如，`Field2D.image` 将分箱顺序
`(nx, ny)` 转换为图像顺序 `(ny, nx)`，并保留像素边界。
修改适配逻辑前，用非方形网格和一个已知像素检验结果。

## record

用生成记录的接口核对字段顺序、缺失值和来源。例如，`first_infall` 返回的记录中，
`outer` 和 `inner` 各自保存一个 `FirstCrossing`。
修改记录结构前，在[组装历史测试](../../tests/test_assembly.py)中验证区间端点不完整的情形和已保存的结果引用。

## result

通过 `Result` 检查执行状态，用 `.value` 取得科学测量结果。
读取 `DehnenResult` 的 `pattern_speed` 前，先检查 `detected` 和 `reason`。
扩展可保存的结果时，参考[恒星棒测试](../../tests/test_dehnen.py)，检验字段名、单位和可选诊断信息
经 `ValueCodec` 编码、解码后是否保持一致。

## interface

实现调用方要求的方法。例如，`CardRenderer` 提供 `card(card)`，在生成 HTML 时对用户文本转义。
在[显示测试](../../tests/test_display_styles.py)中用实际卡片检验实现。

## class

先核对类的构造方式及其保留的数据。例如，`grid.select("count", "mass.sum")` 创建的
`SavedBins` 不含粒子成员信息。新增下游操作前检查 `keys()`，缺少的字段须在网格仍关联粒子时查询并保留。

## enum

向接收参数的接口传入已声明的枚举成员，例如 `RunOptions(errors=ErrorPolicy.COLLECT)`。
使用收集到的结果前，先检查节点是否失败。新增策略时，在
[执行测试](../../tests/test_calculate_runtime.py)中检验其序列化取值和运行行为。

## exception

捕获调用方能够处理的最具体异常。遇到 `CycleError` 时，同时沿显式依赖和取值为计算器的参数追踪重复节点。
分别测试含环的失败计算图和解除循环依赖后的计算图。

## configuration

通过 `RunOptions` 传递执行设置，例如 `calc.run(sim, options=RunOptions(observe=False))`。
影响科学估计量的参数应保留在计算配方中。在[计算器契约测试](../../tests/test_calculate_contract.py)
中核对新增运行选项是否与允许覆盖的参数一致。

## calculator

优先组合现有计算器，例如用 `x @ y` 按存储顺序组合两个 `Bin1D` 轴。
新增节点种类时，依据[计算器契约](../../pynbodyext/calculate/REFERENCE.md)检查签名编码、重建和展示。
在[签名测试](../../tests/test_signature_roundtrip.py)中验证重建配方的结果是否一致。

## pipeline

用名称到计算器的有序映射构建 `Pipeline`，复用共同依赖。
将公共变换绑定到管线，各输出独有的变换留在其分支内。
在[作用域测试](../../tests/test_pipeline_branch_scopes.py)中反转输出顺序，并检查恢复失败时
即使启用 `collect_partial` 也会停止后续分支。
