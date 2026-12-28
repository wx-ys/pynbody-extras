# TASK-0014 · 统一长方体体积、扩展命名、整数校验和 SQL 历史读取

[English](en.md) · [议题 #110](https://github.com/wx-ys/pynbody-extras/issues/110) · [验证记录](handoff.md)

## 范围

解决 [TASK-0013](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0013/zh-CN.md) 的四项遗留问题。保留选区掩码、有效的测量配方、扩展接口、引用顺序和存储格式。

## 验收

- [x] P0。`Cuboid(-1)` 和 `Cuboid(-1, -2, -3)` 的体积分别为 8 和 48。覆盖显式边界、物理单位、动态参数和周期边界。缺少盒长时拒绝含义不明的逆序区间。
- [x] P1。拒绝与管线或密度查询冲突的旧式派生键。覆盖两种注册顺序、失败时状态不变、无冲突旧名称和配方回放。
- [x] P1。测量与分箱选择器共用整数校验。接受范围内的 Python 和 NumPy 整数，提前拒绝时间间隔、布尔值及浮点数。保留各参数的报错和有效配方签名。
- [x] P2。限制 SQL 列出当前及历史引用时同时缓存的载荷数。两个后端均保留一次有序读取、带类型的键和损坏检查。测量长版本历史下的峰值内存。

## 决策与验证

遵循 [ADR-033](../../adr/0033-bin-measurements-and-posts.md)。注册时按现有语法判断名称冲突，保持解析优先级和已存标识不变。将标量校验放在计算与属性共用的工具层。使用单个有序 SQL 游标，逐条校验后释放载荷。仅读元数据无法核对已存记录与键的一致性。计算层变更提交人工评审。

先运行专项回归，修复后复测，再执行 Makefile 检查和全量测试。交接记录列出实测后端、工作负载及局限。

## 结果

[PR #111](https://github.com/wx-ys/pynbody-extras/pull/111) 已合并到 `32fadd6`。

| 范围 | 结果 | 兼容性 |
| --- | --- | --- |
| [长方体边界](../../../pynbodyext/filters/README.zh-CN.md#长方体的边界和体积) | `c559de8` 与筛选掩码共用默认角坐标和单次跨周期处理。无快照时按轴换算两端坐标。 | 几何宽度超过一个周期时会计入重复区域。升级 pynbody 后需复测其私有边界方法。 |
| [扩展注册](../../../pynbodyext/calculate/bins/README.zh-CN.md#增加一个量或后处理) | `6a1fb10` 修改注册表前，检查受影响的查询和含点旧名称。 | 注册冲突统一抛出 `ValueError`。直接重复注册 `density` 时原先会抛出 `KeyError`。自定义匹配器在类创建期间应使用 `cls`。 |
| [计数与索引](../../../pynbodyext/util/_integers.py) | `a78cdb3` 统一标量校验，合并扁平与逐轴分箱选择逻辑，保留配方参数的标量类型。 | 保留负索引、切片和布尔掩码。拒绝混用布尔值和整数的编号列表。 |
| [SQL 引用](../../../pynbodyext/sql/store.py) | `59b8119` 在同一读快照中按序校验记录。若传入自动提交的 PostgreSQL 引擎，仅本次读取使用事务。 | 保留表结构、排序及带类型的身份。仍逐条读取载荷以验证完整性，返回列表随引用数增长。 |

每个版本 256 KiB，共 256 个版本时，Python 分配的峰值内存从约 65 MiB 降到 SQLite 的 0.655 MiB、PostgreSQL 的 2.412 MiB。详见[测量过程和限制](handoff.md#history-memory-check)。
