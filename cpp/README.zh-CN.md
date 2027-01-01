# 原生引力求解器与测量内核

[English](README.md) · [安装](../README.zh-CN.md#安装) · [包导航](../pynbodyext/README.zh-CN.md) · [数组归属](../docs/adr/0038-native-array-ownership.md)

[bindings/module.cpp](bindings/module.cpp) 定义可选的 pybind11 模块 `pynbodyext._native`。
Python 负责粒子选择、单位换算和配方定义，C++ 处理数值数组。调用返回前请勿修改借用的输入。
可复用的 [Gravity](../pynbodyext/gravity/base.py) 持有独立的源数据。修改位置、质量或软化长度后需重建求解器。

## 按任务查找源码

| 任务 | 原生源码 | Python 接口 | 测试 |
| --- | --- | --- | --- |
| 检查扩展加载 | [bindings/module.cpp](bindings/module.cpp) | [util/deps.py](../pynbodyext/util/deps.py) | [可用性](../tests/test_native_availability.py) |
| 拟合椭圆等光度线 | [谐波求解器](image/isophotes.cpp) | [图像坐标与单位](../pynbodyext/imaging/image/_ellipse.py) | [剖面](../tests/test_fit_isophotes.py)、[回放](../tests/test_fit_isophotes_post.py)、[并行拟合](../tests/test_isophote_parallel.py)、[基准测试](../benchmarks/compare/isophote_scaling.py) |
| 拟合奇数阶速度谐波 | [Kinemetry](image/kinemetry.cpp)、[共用探测器与谐波方程组](image/ellipse.hpp) | [速度单位与剖面](../pynbodyext/imaging/image/_kinemetry.py) | [速度场](../tests/test_kinemetry.py)、[回放](../tests/test_kinemetry_post.py) |
| 投影粒子速度并累积孔径统计量 | [运动学内核](measurements/kinematics.cpp) | [速度矩](../pynbodyext/calculate/bins/_measurements/_kinematics.py)、[孔径](../pynbodyext/kernels/kinematics.py) | [NumPy 对照](../tests/test_projected_kinematics_native.py) |
| 对探测器矢量场做纹理滤波 | [经典、增强和有向 LIC](image/lic.cpp)、[Fast LIC](image/lic_fast.cpp)、[UFLIC](image/lic_unsteady.cpp) | [静态](../pynbodyext/imaging/image/lic.py)、[时序](../pynbodyext/imaging/image/uflic.py) | [直接与有向积分](../tests/test_lic_native.py)、[滑动窗口](../tests/test_lic_fast_native.py)、[有序散射](../tests/test_uflic_native.py) |
| 联合求值与潮汐张量 | [粒子对导数](gravity/field.cpp)、[打包与直接循环](gravity/direct.cpp) | [固定场](../pynbodyext/gravity/_solver.py) | [联合与单量对照](../tests/test_gravity_joint.py)、[强抵消](../tests/test_gravity_precision.py) |
| 周期镜像与倒空间求和 | [屏蔽核](gravity/periodic.cpp)、[傅里叶求和](gravity/reciprocal.cpp) | [Ewald](../pynbodyext/gravity/_ewald.py) | [参考解及势零点](../tests/test_gravity_ewald.py)、[结构因子](../tests/test_gravity_modes.py) |
| 网格沉积、插值与短程直接求和 | [网格权重](gravity/mesh.cpp)、[邻域链表](gravity/short_range.cpp) | [FFT 与自项](../pynbodyext/gravity/_mesh.py)、[长短程分裂](../pynbodyext/gravity/_split.py) | [模式检验](../tests/test_gravity_mesh.py)、[局部细化](../tests/test_gravity_refinement.py) |
| 平移多极矩与局部展开 | [逐点遍历](gravity/walk.cpp)、[双树遍历](gravity/fmm.cpp)、[平移算子](gravity/multipole/local.cpp) | [共享层级结构](../pynbodyext/gravity/_hierarchy.py) | [逐点遍历](../tests/test_gravity_walk.py)、[FMM 与误差控制](../tests/test_gravity_fmm.py) |
| 求引力势或加速度 | [直接求和](gravity/direct.cpp)、[软化核](gravity/kernel.cpp)、[八叉树](gravity/octree.cpp)、[树遍历](gravity/traversal.cpp)、[多极展开](gravity/multipole/) | [快照换算](../pynbodyext/gravity/pyn_gravity.py)、[求解器](../pynbodyext/gravity/base.py) | [求解器](../tests/test_gravity.py)、[数组视图](../tests/test_gravity_views.py)、[匹配粒子与软化](../tests/test_gravity_particle_targets.py) |
| 用展开系数求平滑势和梯度 | [球谐和柱谐势场](measurements/orbit_fields.cpp) | [势模型](../pynbodyext/analysis/potential.py) | [数值一致性、坐标轴和定义域检查](../tests/test_orbit_native.py) |
| 按局部度量搜索六维椭球 | [共享搜索树](measurements/phase_space.cpp) | [熵划分与核估计](../pynbodyext/kernels/_phase_space.py) | [穷举和变换坐标搜索对照](../tests/test_phase_space_native.py) |
| 按切片生成 SPH 粒子与网格单元的配对 | [image/scatter.cpp](image/scatter.cpp) | [_sph/scatter.py](../pynbodyext/calculate/bins/_sph/scatter.py) | [支撑范围](../tests/test_scatter_support.py)、[数组视图](../tests/test_scatter_views.py) |
| 选择二维 SPH 粒子图像并融合加总 | [事件索引](image/scatter_index.hpp)、[归约](image/scatter_sums.hpp) | [行块调度](../pynbodyext/calculate/bins/sph_render.py) | [索引](../tests/test_scatter_index.py)、[累加](../tests/test_scatter_sums.py)、[渲染](../tests/test_sph_centre.py) |
| 求普通分箱的分位数 | [measurements/percentile.cpp](measurements/percentile.cpp) | [_query_engines.py](../pynbodyext/calculate/bins/_query_engines.py) | [分位数](../tests/test_bin_native_percentiles.py) |
| 选择椭球壳成员 | [measurements/ellipsoid.cpp](measurements/ellipsoid.cpp) | [shape.py](../pynbodyext/extensions/properties/shape.py) | [壳层成员](../tests/test_ellipsoid_native.py) |
| 投影笛卡尔网格和光锥壳层 | [measurements/grid_projection.cpp](measurements/grid_projection.cpp) | [有序弦长](../pynbodyext/util/rays.py) | [射线](../tests/test_grid_projection_native.py)、[角点与薄层](../tests/test_scientific_boundaries.py)、[光锥](../tests/test_lightcone_native.py) |
| 追踪笛卡尔单元与有序合成发射量 | [穿格](measurements/grid_projection.cpp)、[合成](measurements/volume.cpp) | [渲染](../pynbodyext/imaging/volume/render.py)、[传递](../pynbodyext/imaging/volume/transfer.py) | [原生结果对照](../tests/test_volume_native.py) |
| 按相机射线顺序追踪自适应叶单元 | [穿越叶网格](measurements/grid_projection.cpp) | [叶网格体数据](../pynbodyext/viz/leaves.py) | [周期与有限路径](../tests/test_leaf_native.py) |
| 平滑笛卡尔场并沿物理轴求导 | [可分离高斯与有限差分](measurements/volume_ops.cpp) | [体操作](../pynbodyext/calculate/bins/_volume_ops.py) | [参考实现对照](../tests/test_volume_grid_ops.py)、[原生输入](../tests/test_volume_grid_ops_native.py) |
| 比较两个线性波段或拉伸三个通道 | [比值、色差与 RGB](measurements/multiband.cpp) | [MultibandImage](../pynbodyext/imaging/volume/multiband.py) | [原生结果对照](../tests/test_volume_multiband_native.py) |
| 非连续数组换算单位并应用遮罩 | [数组转换](measurements/viz_arrays.cpp) | [图像和网格输入](../pynbodyext/calculate/bins/_viz_arrays.py) | [原生结果对照](../tests/test_viz_array_native.py) |
| 生成全景和等立体角鱼眼射线 | [探测器方向](measurements/wide_camera.cpp) | [相机](../pynbodyext/util/camera.py) | [射线对照](../tests/test_viz_wide_native.py) |
| 查找网格轮廓并插值点采样 | [网格诊断](measurements/mesh_diagnostics.cpp) | [切片和剖面](../pynbodyext/viz/diagnostics.py) | [参数与结果验证](../tests/test_viz_diagnostics_native.py) |
| 计算 Sibson 重叠体积及 Delaunay 四面体定位 | [Voronoi 单元](measurements/voronoi.cpp)、[四面体定位](measurements/dtfe.cpp) | [Sibson](../pynbodyext/imaging/volume/_sibson.py)、[DTFE](../pynbodyext/imaging/volume/_dtfe.py) | [单元重叠](../tests/test_viz_sibson_native.py)、[重心坐标](../tests/test_viz_dtfe_native.py) |
| 稀疏行插值与源点支撑体积积分 | [权重归约](measurements/interpolation.cpp) | [守恒重映射](../pynbodyext/imaging/volume/interpolation.py) | [稀疏输入](../tests/test_viz_interpolation_weights.py)、[质量和重放](../tests/test_viz_interpolation.py) |
| 同一批射线分段上同时累积多个投影 | [多量归约](measurements/observation.cpp) | [数值适配](../pynbodyext/imaging/volume/_reduce.py) | [原生边界](../tests/test_viz_reduce_native.py)、[共用射线](../tests/test_viz_shared_rays.py) |
| 共用端点排序并计算射线分位数 | [累计光程逆分布](measurements/ray_percentiles.cpp) | [分布归约](../pynbodyext/imaging/volume/_distribution.py) | [视线查询](../tests/test_sightline_queries.py)、[精度](../tests/test_ray_percentiles_precision.py) |
| 追踪有限及周期 Voronoi 单元 | [最近点穿胞](measurements/voronoi.cpp) | [生成点索引](../pynbodyext/util/voronoi.py) | [结果对照与数组归属](../tests/test_voronoi_native.py) |
| 定位重建场的采样点并积分 | [中点](measurements/volume.cpp)、[线性采样与积分](measurements/gradient_moments.cpp) | [梯度](../pynbodyext/imaging/volume/gradients.py) | [射线](../tests/test_volume_midpoints_native.py)、[加权积分](../tests/test_volume_moments_native.py) |
| 计算气体传递系数及恒星消光 | [传递](measurements/transfer.cpp)、[星光](measurements/stellar.cpp) | [气体](../pynbodyext/imaging/volume/transfer.py)、[恒星](../pynbodyext/imaging/volume/stars.py) | [系数](../tests/test_volume_coefficients_native.py)、[前景光深](../tests/test_volume_stars_native.py) |
| 测量 Voronoi 单元的体积、体心与包围半径 | [中垂面裁剪与四面体积分](measurements/voronoi.cpp) | [生成点索引](../pynbodyext/util/voronoi.py) | [解析单元与独立的半空间求交](../tests/test_voronoi_cell_geometry.py) |
| 积分速度通道 | [measurements/ppv.cpp](measurements/ppv.cpp) | [ppv.py](../pynbodyext/extensions/properties/ppv.py) | [PPV](../tests/test_ppv_native.py) |
| 守恒沉积 SPH 物理量 | [measurements/deposition.cpp](measurements/deposition.cpp) | [_deposition.py](../pynbodyext/calculate/bins/_measurements/_deposition.py) | [沉积](../tests/test_deposition_native.py) |
| 搜索连通粒子群 | [measurements/clumps.cpp](measurements/clumps.cpp) | [clumps.py](../pynbodyext/extensions/postprocessors/clumps.py) | [粒子群](../tests/test_clumps_native.py) |
| 分块累加统计矩 | [measurements/chunk_moments.cpp](measurements/chunk_moments.cpp) | [particle_chunks.py](../pynbodyext/extensions/properties/particle_chunks.py) | [统计矩](../tests/test_chunk_moments_native.py) |

[measurements/kernels.hpp](measurements/kernels.hpp) 声明注册函数，
[measurements/column.hpp](measurements/column.hpp) 提供带步长的浮点列视图。
测量和 SPH 配对保留了回退实现。引力求解器和 `bins["vcirc"]` 需要原生扩展。

## Fast LIC 回放

两个插值分数均保留双精度。根据起始网格和每个采样点的一个字节即可还原原有的带标记地址。低五位编码 5 × 5 邻域内的网格位移，其余三位标记是否恰好落在网格线上以及两轴的最近像素选择。若遇到无法编码的步长，仍完成首次绘制并丢弃该缓存计划。

整图调用每 64 个种子组成一个写入块。公开批处理绑定保留原数组布局。缓存的大批次用两个位平面把每次命中分配给四个输出区域之一。依次遍历采样行、分块和置位的比特，末尾不足一块的部分也要保持顺序。请在启动 Python 前依次将 `OMP_NUM_THREADS` 设为 1、2、4，运行分区测试。

[Fast LIC 内核](image/lic_fast.cpp)在编译目标本身支持 SSE2 时自动启用。编译时定义 `PYNBODYEXT_LIC_SCALAR`，即可检查关闭显式向量指令后的追踪和回放。若单独比较回放，原生计划提供 `simd_width`、`sample_count` 和 `render(noise, kernel, simd=False)`。[一致性测试](../tests/test_lic_fast_simd.py)将两条路径与有序原生批处理逐项比较。缓存容量的估算见[使用指南](../docs/line_integral_convolution.zh-CN.md)。

## SPH 行块

[ADR-058](../docs/adr/0058-centre-sampled-sph.zh-CN.md) 只适用于二维中心采样。
至少 4096 个粒子图像、至少 8 个行块且预计活跃比例低于一半时，才尝试按事件顺序更新位集。
按原序号取出图像，保留不同的周期副本。索引在批次结束时释放。
内置加总类批次在至少 4096 个粒子图像时可单独启用融合归约。
线程各自负责一组互斥的像素，在每个像素内保持原加法顺序和双精度乘积舍入。
索引和融合行块的临时工作区分别设 512 MiB 上限，快照、结果和回退配对缓冲区另计。
构建索引失败时保留全量扫描。无法融合的批次或溢出的行块回退至原配对路径。

## 周期重建

[周期 DTFE](measurements/dtfe.cpp) 接收归一化坐标和每个四面体的四个 uint32 编码。编码为生成元索引加上生成元总数乘以三位镜像偏移。定位器自行持有构造后所需的数据。跨边界的查找副本不额外计入体积。[Sibson](measurements/voronoi.cpp) 可裁切新单元或各原单元，并考虑查询点自身的镜像边界。严格沿坐标轴共线时可以直接裁切条带。

修改后运行[分块测试](../tests/test_viz_dtfe_memory.py)、[共线积分](../tests/test_viz_mesh_lines.py)与 [Sibson 压力测试](../tests/test_viz_sibson_performance.py)。见 [ADR-049](../docs/adr/0049-periodic-mesh-memory.md) 与[独立进程基准](../benchmarks/compare/viz_mesh_scaling.py)。

[稀疏采样](measurements/interpolation.cpp) 在一次遍历中将每行查询权重应用于多个物理量。非有限值只影响具有正权重的对应列。跨块累积全域支撑量时，为每个源点保留求和补偿项。调用期间须保持借用的输入不变。见 [ADR-050](../docs/adr/0050-shared-mesh-grids.md) 与[原生一致性测试](../tests/test_viz_multifield_native.py)。

## 轨道势场

[柱坐标求值器](measurements/orbit_fields.cpp)接收 1 + 2m 个实振幅，最高 m = 128。
维数检查须与 [NumPy 求值器](../pynbodyext/kernels/_cylindrical.py) 的
`MAX_HARMONIC` 一致。原生三角递推每点使用常量空间。使用超过 32 阶的网格前，
重新编译并运行[轴线与一致性测试](../tests/test_orbit_native.py)和
[方位精度实验](../benchmarks/compare/adaptive_angular.py)。

## 重新编译与验证

准备 C++17 编译器后，在仓库根目录运行以下命令。[setup.py](../setup.py) 会探测 OpenMP。
若探测失败，将编译单线程版本。也可显式设置 `PYNBODYEXT_OPENMP=0` 以使用单线程。

```sh
uv sync --frozen --all-packages --all-extras --reinstall-package pynbodyext-core
uv run --no-sync python -c "import pynbodyext._native as native; print(native.__file__)"
uv run --no-sync python -m pytest tests/test_native_build_flags.py tests/test_native_availability.py
```

确认导入成功后，按表中对应任务运行测试。具备 Make 和 g++ 时，`make cpp-test` 可运行独立的
[引力测试](gravity/tests/test_core.cpp)。用 `make test-all` 运行完整 Python 测试集。

[直接求和](gravity/direct.cpp)和[树遍历](gravity/traversal.cpp)先引入
[rounding.hpp](gravity/rounding.hpp)，让 GCC 和 Clang 分开执行普通乘加。
联合求值时，即使同时需要保存更多变量，每个输出的累加次序和舍入也与单独求值一致。
距离和周期位移中显式调用的 `std::fma` 仍然有效。独立测试要求同一构建中，连续存储、
奇数个目标及自身求值的结果均**逐值相等**。支持 x86-64-v3 的机器可用 GCC 运行
`make cpp-test OMP_FLAGS="-fopenmp -march=x86-64-v3 -ffp-contract=fast"`
复核融合乘加的影响。不同 CPU 之间不要求逐位一致。
