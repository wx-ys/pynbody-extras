# 性能测量

[English](README.md) · [仓库地图](../README.zh-CN.md#仓库地图) · [原生计算](../cpp/README.zh-CN.md)

| 想比较什么 | 入口 |
| --- | --- |
| 多个版本的引力计算耗时 | [ASV 引力测试](bench_gravity.py)和[配置](../asv.conf.json) |
| 两份代码的分位数、速度矩与椭球壳结果 | [particle_kernels.py](compare/particle_kernels.py) |
| 投影图、光锥和速度立方体 | [projections.py](compare/projections.py) |
| 粒子沉积、团块、目录统计和分块归约 | [deposition_and_groups.py](compare/deposition_and_groups.py) |
| 日志模式和事务大小对 SQLite 的影响 | [独立 CI 脚本](../scripts/benchmark_sqlite.py)仅依赖标准库。 |

## 对比两份代码

两次运行使用相同解释器和快照。安装开发环境后，用 `make test-data` 准备
`testdata/gadget1.snap`，也可以通过 `--snapshot PATH` 指定快照。
在仓库根目录连续运行同一脚本，将 `../baseline` 替换为基线版本的检出目录。

```sh
python benchmarks/compare/particle_kernels.py --source ../baseline --save before.npz
python benchmarks/compare/particle_kernels.py --source . --compare before.npz
```

上表三个科学测量脚本由 `scripts/benchmark_<topic>.py` 移至
`benchmarks/compare/<topic>.py`。[共享入口](compare/_comparison.py)将 OpenMP 和 BLAS
限制为单线程，打印实际导入的源码和内核可用性，先核对结果和单位，再报告计时中位数。
PPV 要求逐元素相等，其他浮点量采用 `rtol=atol=1e-12`。跟踪的峰值不包含未被追踪的原生内存分配。
请勿提交生成的 NPZ 文件。
