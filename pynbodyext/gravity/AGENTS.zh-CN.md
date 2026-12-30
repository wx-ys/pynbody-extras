# 维护引力接口

[English](AGENTS.md) · [上层约定](../AGENTS.zh-CN.md) · [用法](README.zh-CN.md)

- 先看[求解契约](README.zh-CN.md)与 [ADR-088](../../docs/adr/0088-gravity-solvers.zh-CN.md)。
  新方法在[方法列表](../kernels/gravity_options.py)和[固定场分发器](_solver.py)注册。
  [共用记录](_contract.py)独立于求解后端及源粒子容器。
  按势、加速度、加速度雅可比矩阵的顺序返回，分块诊断应累积。只排除匹配行的中心项，
  保留有限镜像贡献。不能从目录猜测周期边界。
- 按职责修改内核。[层级遍历](_hierarchy.py)包装已有八叉树。
  [坐标处理](_coordinates.py)与周期参考解和局部细化共用坐标区间。
  补偿求和的相位与力臂共用 [periodic_offset](../kernels/neighbourhood.py)。
  [Ewald](_ewald.py)管理参考模式。[屏蔽核](_screening.py)共用径向系数、
  均值及各层的短程配对。[网格](_mesh.py)管理传递函数和
  对角修正。[分裂](_split.py)只组合一份长程和一份短程场。
  [局部细化](_refinement.py)只用于 P³M。参考解不采样网格。
- 快照适配共用 [`_prepare_gravity`](pyn_gravity.py)。在 [base.py](base.py) 处理树参数、缓存和原有的原生调用。保留单次调用覆盖选项后的默认树配置。
- [依赖探测](../util/deps.py)区分扩展缺失和加载失败。新增绑定通过 `require_native_symbol` 按需查找。保留警告与失败原因，见[可用性测试](../../tests/test_native_availability.py)。
- 数值改动需对照[周期参考解](../../tests/test_gravity_ewald.py)、
  [傅里叶模式](../../tests/test_gravity_mesh.py)、[势的导数](../../tests/test_gravity_derivatives.py)、
  [短程配对](../../tests/test_gravity_split.py)、
  [树遍历](../../tests/test_gravity_walk.py)、[局部平移](../../tests/test_gravity_fmm.py)和
  [调用方](../../tests/test_gravity_analysis.py)。单位或所有权变化时核对
  [固定快照场](../../tests/test_gravity_snapshot_field.py)。调整默认值前，以物理设定
  相同的[性能测试](../../benchmarks/README.zh-CN.md)复测。
- 先用[单点质量测试](../../tests/test_pyn_gravity.py)核对单位和软化，再用[求解器测试](../../tests/test_gravity.py)比较直接求和与树近似，并核对[数组所有权](../../tests/test_gravity_views.py)。涉及 [C++ 求解器](../../cpp/gravity/)时按仓库约定记录决策、安排人工复核并运行 `make cpp-test`。
