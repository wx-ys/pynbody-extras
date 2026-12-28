# 维护快照扩展

[English](AGENTS.md) · [模块归属](../AGENTS.zh-CN.md) · [字段](README.zh-CN.md) · [决策](../../docs/adr/0080-snapshot-boundary.zh-CN.md)

- 先核对已安装的 pynbody 读取器、粒子族映射、名称映射和单位属性。原生读取器适配放在 [_loader.py](_loader.py)，文件集合校验放在 [arepo.py](arepo.py)，列约定归 [_arepo_schema.py](_arepo_schema.py)。限量分块输出归[产品层](../products/AGENTS.zh-CN.md)。
- 仅在 [GasFieldSnap](derived.py) 上注册无参数逐粒子气体字段。与计算器共享[数值内核](../kernels/thermochemistry.py)和[粒子输入校验](../util/_particle_fields.py)。依赖只指向内核与通用工具。
- 运行[原生读取](../../tests/test_arepo_snapshot.py)、[分块读取](../../tests/test_arepo.py)、[缓存隔离](../../tests/test_particle_cache_gadget.py)及[访问顺序](../../tests/test_snapshot_fields.py)测试。升级 pynbody 时复核原生分派、失败时延迟合并、单位转换、精确 ID、粒子族冲突和命名重放。
- 升级 pynbody 或 h5py 时，执行[重复打开检查](../../benchmarks/README.zh-CN.md)，核对不同快照间的默认单位缓存。尺度因子由各快照提供。
