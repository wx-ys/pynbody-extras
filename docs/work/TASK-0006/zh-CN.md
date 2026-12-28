# TASK-0006 · 用真实 TNG 子树核对 SubLink 主分支和 Study 时间轴

[English](en.md) · [FEAT-0027](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0027/zh-CN.md) · [FEAT-0028](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0028/zh-CN.md) · [交接记录](handoff.md)

## 背景

合成测试覆盖遍历和持久化。选一份 TNG50 子树，要求有已知后代、独立核对的前驱和匹配的目录版本。粒子数据保存在 Git 之外。

## 验收与验证

- [ ] 记录发行版、树版本、快照号和 SubfindID。独立沿源文件 FirstProgenitorID 指针追踪，逐点核对导入后的 (SnapNum, SubfindID)。
- [ ] 故意留出一处目录绑定。检查 Study 保留实际节点和正确的缺测原因，跳过的快照不补点。选一项测量与直接计算对照数值和单位。
- [ ] 移开源树后重开，核对固定版本引用和导出时间轴。解释科学结果前先记录数据来源和差异。
