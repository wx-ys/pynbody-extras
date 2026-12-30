# 性能测量

[English](README.md) · [仓库地图](../README.zh-CN.md#仓库地图) · [原生计算](../cpp/README.zh-CN.md)

| 想比较什么 | 入口 |
| --- | --- |
| 作用量精度、相位覆盖与迁移收支 | 运行 [actions.py](compare/actions.py)，传入 `--particles 384 --scan`。实测序列见[重放说明](../docs/migration.zh-CN.md)。 |
| 静态势的信号恢复和速度 | [解析对照](compare/adaptive_accuracy.py)、[局部力矩](compare/adaptive_angular.py)、[下游对照](compare/adaptive_dynamics.py)、[规模测试](compare/adaptive_scaling.py)和[实测结果](../docs/adaptive_validation.zh-CN.md) |
| 给定精度下各引力方法的开销 | [相同物理问题、内存、误差与 Pareto 前沿](gravity.zh-CN.md) |
| 多个版本的引力计算耗时 | [ASV 引力测试](bench_gravity.py)、[固定场](bench_gravity_solvers.py)和[配置](../asv.conf.json) |
| 能检出哪些光度成分 | [复现实验，检查独立对照、区间覆盖、掩膜噪声以及单独的性能验收](photometric_validation.zh-CN.md)。 |
| 二维拟合的时间、内存和可辨识性 | 运行 [photometric_decomposition.py](compare/photometric_decomposition.py) 并传入 `--size 64 --repeats 3 --draws 16`，比较变量投影、联合求解和固定几何，检验纯盘与注入核球。另加 `--sampling` 可测量 25 个亚像素位置的点源误差。 |
| 恒星特征的精度和矩缓存的性能收益 | 运行 [stellar_decomposition.py](compare/stellar_decomposition.py) 并传入 `--particles 20000 --repeats 3 --auto`，对比后验概率差、耗时中位数和追踪到的峰值内存。 |
| 绘制已有恒星分解结果的开销 | 运行 [stellar_maps.py](compare/stellar_maps.py) 并传入 `--particles 100000 --repeats 3`，检查质量收支，分别测硬分类与软权重投影、速度矩、轨道坐标平面和整张总览图的渲染。耗时和追踪峰值不含初始测量、拟合及文件写入。 |
| 固定势反演的时间和内存 | 用 [schwarzschild.py](compare/schwarzschild.py) 单独测试积分、分块写入、贡献矩阵、重放与拟合。[设置和实测](../docs/schwarzschild_performance.zh-CN.md) |
| 张量维里归约和重用加速度的开销 | 运行 [tensor_virial.py](compare/tensor_virial.py) 并传入 `--particles 200000 --repeats 5`，对比逐粒子外积和分块归约的耗时与追踪峰值。另用 `--particles 10000 --targets 256 --repeats 3` 验证重力树和复用路径。 |
| 径向边界、自旋复用、按需气体字段 | 用同一解释器对各工作树运行 [grid_measurements.py](compare/grid_measurements.py) 和 `--source . --particles 200000 --repeats 7`，对照调用数、残差、耗时中位数和跟踪的峰值内存。 |
| 两份代码的分位数、速度矩与椭球壳结果 | [particle_kernels.py](compare/particle_kernels.py) |
| 投影图、光锥和速度立方体 | [projections.py](compare/projections.py) |
| 粒子沉积、团块、目录统计和分块归约 | [deposition_and_groups.py](compare/deposition_and_groups.py) |
| 五个可选体渲染内核对 AGORA 视图的影响 | [volume.py](compare/volume.py) |
| 笛卡尔体和多波段图像后处理的耗时 | [volume_posts.py](compare/volume_posts.py) |
| 连续和反向步长网格的单位转换与遮罩耗时 | [viz_arrays.py](compare/viz_arrays.py) |
| AGORA 多物理量共享观测的射线数、内存与耗时 | [viz_observations.py](compare/viz_observations.py) |
| 共享 SPH 邻域时各图的一致性与重复计算开销 | [sph_fields.py](compare/sph_fields.py) |
| 上游 SPH 投影的并发、平滑长度缓存和局部放大误差 | [sph_render.py](compare/sph_render.py) |
| 网格中心采样的全量扫描、事件索引与融合归约 | [sph_centre.py](compare/sph_centre.py) |
| WebGPU 与 NumPy 的预览总耗时和像素差异 | [viz_preview.py](compare/viz_preview.py)，需 gpu 扩展和可用适配器 |
| 点插值对已知场的重建效果 | [viz_reconstruction.py](compare/viz_reconstruction.py) 在小网格上检验常数场、线性场、周期性和采样质量。 |
| 周期 DTFE 构网的内存和 Sibson 查询耗时 | [viz_mesh_scaling.py](compare/viz_mesh_scaling.py) |
| 日志模式和事务大小对 SQLite 的影响 | [独立 CI 脚本](../scripts/benchmark_sqlite.py)仅依赖标准库。 |

## 比较二维中心采样

先[重建原生扩展](../cpp/README.zh-CN.md)，固定 `OMP_NUM_THREADS`。各模式独立运行，以便比较进程峰值内存。
`scan` 强制全量扫描并保留配对，`index` 允许保序行块筛选，`auto` 还允许对加总类批次使用融合内核。

```sh
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant scan --save .cache/sph/scan.npz
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant index --compare .cache/sph/scan.npz
uv run --no-sync python benchmarks/compare/sph_centre.py --case sparse --variant auto --compare .cache/sph/scan.npz
```

合成数据可选 `small`、`sparse`、`dense` 或 `wide`。将三条命令中的 `--case sparse` 都换为
`--snapshot output/snapdir_099/snap_099 --cache .cache/sph --resolution 1000 --repeats 1` 可检查完整气体族。
使用相同缓存，区分首次准备和命中。默认查询计数、面密度和温度的质量加权总和。
三条命令都加 `--mixed` 可检查面密度及温度、磁场模长的质量加权均值。

记录准备耗时和每个新视图的墙钟时间，包括索引构建、配对、归约和融合调用计时。各分项不包含所有筛选、复制和换算开销。
检查实际命中的路径。`indexed` 为假或 `fused_slabs` 为零可能表示工作量不足或存在不支持的字段。
核对字段顺序、名称、单位、图像范围和原始像素（含 NaN）。默认重复三次，`peak_mib` 包含导入、数据和验证开销。

## 核对 SPH 投影与局部放大图

第一条命令使用固定随机种子生成粒子。第二条需要本地快照，与[四图示例](../examples/README.zh-CN.md)使用相同的视场和物理量。先选空缓存目录，重复运行时保留目录并换一个输出文件名，检查两个粒子族各自的 `cache_hit`。

```sh
uv run --no-sync python benchmarks/compare/sph_render.py --workers 4 --repeats 3
uv run --no-sync python benchmarks/compare/sph_render.py --snapshot output/snapdir_099/snap_099 --cache .cache/sph --resolution 1000 --workers 4 --repeats 3 --output .cache/sph/measurements.json
```

记录加载、分箱、平滑长度准备和出图的墙钟秒数。气体三图先预热，再新建视图比较逐项、合批串行和合批并行的投影次数及耗时中位数，逐像素检查结果和单位。可以用 `--box-reference maps.npz` 对照先前同一快照和分辨率的四图数据包。保持邻居数、线程配置、粒子顺序和软件版本一致。

加 `--zoom` 比较全分辨率和近似六图。`--zoom-reference old.npz` 还会严格核对旧近似结果。报告单独统计有限值掩码变化、零值变化、共同有限像素的最大绝对误差和相对 L1 误差。相对误差第 99 百分位仅使用共同有限且参考值非零的像素。

## 测量周期网格

每次重复都启动独立解释器，默认使用两个 OpenMP 线程和一个 BLAS 线程。
保持其他选项不变，加上 `--source ../baseline` 可测量另一份为相同解释器
构建的代码。脚本核验 Python 包和原生模块的加载路径，在 JSON 输出中记录两者。

```sh
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case dtfe --sites 10000 --queries 4096 --repeats 3
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case sibson --sites 2000 --queries 128
uv run --no-sync python benchmarks/compare/viz_mesh_scaling.py --case collinear --queries 1
```

`build_ms` 记录从准备好的 Voronoi 体构造插值器的时间，`sample_ms` 记录首批查询耗时。
进程常驻内存峰值以 MiB 计，包含导入和原生内存。对比构造后的 `build_peak_mib` 和
构造前的 `before_build_peak_mib` 峰值。随机单位盒算例核对平移整盒后的采样结果。
DTFE 还核对盒体积和顶点密度的积分总质量。共线算例在 0.01 × 1 × 2 kpc 的周期盒内
固定 201 个共线站点，取前 1 至 16 个查询点检验权重和。旧内核每个查询可能耗时数秒。

## 用分文件 AREPO 气体快照核验

可对公开宇宙学盒子或多个 TNG 缩放模拟输出[比对原生读取与分块流](compare/snapshot_io.py)。脚本遍历有质量粒子的全部行，逐类型对照稀疏样本的 ID 顺序、物理量和可用的气体字段，报告 ID 摘要、实际耗时和跟踪到的峰值分配字节数。峰值不表示进程驻留内存，也不包含文件系统缓存。输入应采用默认粒子族映射、标准列名和只有标识信息的示踪粒子，运行期间保持不变。

```sh
uv run --no-sync python benchmarks/compare/snapshot_io.py --all-ids testdata/arepo/cosmobox_015.hdf5
uv run --no-sync python benchmarks/compare/snapshot_io.py --physical-first --rows 64 --chunk-size 131072 /path/to/snapdir_099
uv run --no-sync python benchmarks/compare/snapshot_io.py --repeat-opens 5 testdata/arepo/cosmobox_015.hdf5
```

使用 `--all-ids` 逐类型对照原生完整 ID 列与分块流的摘要。这项附加检查需要容纳整列的内存，省略该选项即可限制内存占用。

单独使用 `--repeat-opens` 检查内存残留。预热后交替按正反顺序访问各快照，从根快照和副本分别读至多八个物质粒子 ID，检查回收后快照、副本与 HDF5 句柄是否释放，并报告跟踪到的残留字节数。用同一组输入比较不同版本的趋势。即使只读少量粒子，也会受 [h5py 注册表修复](../docs/adr/0080-snapshot-boundary.zh-CN.md)影响。

[快照网格检查](compare/viz_snapshot_mesh.py) 校验列结构后，通过普通 pynbody 读取器使用数据集的 CGS 属性换算坐标、质量、速度与比内能，保留网格参考约定。先检查输入。

```sh
uv run --no-sync python benchmarks/compare/viz_snapshot_mesh.py --snapshot /path/to/snapdir_198 --inspect
uv run --no-sync python benchmarks/compare/viz_snapshot_mesh.py --snapshot /path/to/snapdir_198 --sites 24576 --queries 2048 --resolution 18 --block-shape 7 8 5 --batch-size 1024 --method both
```

默认选取 512 个气体生成元。固定种子抽样会改变剖分，守恒目标是所选气体的总质量。若需全量计算，将检查返回的气体点数传给 `--sites`。内存允许同时处理四个块时，可为周期 DTFE 传入 `--workers 4`。脚本对比分列与联合采样、周期平移、内存网格、临时 HDF5 网格及局部读回。对比时会保留内存版结果，宜选择适中的分辨率。

## 对比体与多波段后处理

```sh
uv run --no-sync python benchmarks/compare/volume_posts.py --threads 4 --repeats 7
```

脚本用含缺测单元的 128 × 96 × 80 合成体网格与 1024 × 768 的非连续图像平面计时。
它验证公开接口确实调用了原生内核，交替测量两条路径，比较所有值及缺测位置。
耗时不含构建输入、射线追踪、渲染和磁盘访问。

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

## 在同一份代码中对比体渲染内核

[重新构建扩展](../cpp/README.zh-CN.md#重新编译与验证)，用 `make test-data` 准备
`testdata/arepo/agora_100.hdf5`。在仓库根目录运行以下命令。

```sh
uv run --no-sync python benchmarks/compare/volume.py --threads 4 --repeats 4
```

基线只停用 `volume_midpoints`、`gradient_sample`、`gradient_moments`、
`stellar_light` 和 `volume_coefficients`。两条路径均保留原生穿胞与气体发射合成。
默认请求 4 个 OpenMP 线程和 1 个 BLAS 线程。两条路径各预热一次，逐轮交换计时顺序，
报告各自的耗时中位数、两者之比和最大绝对误差。每行还列出预热时实际返回结果的新内核。

- [笛卡尔速度视图](../examples/render_volume.py)使用 96 × 64 × 48 的 CIC 网格。
- 用 96 × 60 的[倾斜相机](../examples/evolve_volume.py)测量密度加权的视向速度，
  再渲染有灰色消光的气体和恒星。两个场的梯度均使用 12 个近邻。
- 用同一相机渲染[经三波段尘埃消光的恒星族](../examples/render_stellar_dust.py)，
  对气体密度做守恒重建，尘埃与金属质量比为 0.3。AGORA 的恒星族查表越界警告符合预期，
  此处仅检验数值一致性。

计时涵盖完整投影或渲染，排除加载、沉积、单元几何计算、梯度拟合和结果校验。
每次运行的视向速度图（km/s）或线性 RGB、透射率和覆盖率数组都必须在
`rtol=atol=1e-12` 的容差内与基线一致。

## 可复现的数值核对

在已构建的工作区根目录运行，固定输入版本和线程数。[树与散射](compare/tree_scatter.py)使用本地 Gadget 样本与种子 23。
先逐位比对更新和重建的树，再对 20 个目标点用显式求和核对加速度与势，最大绝对误差除以峰值应小于 1e-13。
200 组分块测试独立枚举相交区间。查表前先求距离与光滑长度之比，保留舍入顺序，代数等价的平方写法可能跨越表格边界。

分别在两个工作区运行[原生数组对照](compare/native_arrays.py)，指定输出 JSON 路径，第二次加 `--check old.json`。
先比较形状、单位、数据类型和内容，再比较耗时。在独立 Windows 进程分别用 `f4` 和 `f8` 运行[内存峰值](compare/windows_peak.py)。
百万粒子驻留内存后峰值未增加只能约束历史最高用量。长期所有权规则见 [ADR-038](../docs/adr/0038-native-array-ownership.md)。

[气体平衡](../docs/thermochemistry.zh-CN.md)核对时，将未屏蔽参考表作为 [validate.py](compare/thermochemistry/validate.py) 的第一个输入。
用同一张表、快照和首个目录分片运行 [observations.py](compare/thermochemistry/observations.py) 对照孔径结果。
记录表格版本、屏蔽条件和孔径。两项可选检查需要本地输入，均可用 `--help` 查看参数。
