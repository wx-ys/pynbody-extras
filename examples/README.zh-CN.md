# 可运行示例

[English](README.md) · [安装](../README.zh-CN.md#安装) · [数据库指南](../docs/database.zh-CN.md)

[第一次分析](first_analysis.py)只需核心包。在仓库根目录运行 `uv run --no-sync python examples/first_analysis.py`。示例会核对球内恒星质量、离散半质量半径、主轴、质量图及配方回放，无需快照或数据库。

安装完整开发环境后，在仓库根目录执行下列命令。下表中的示例都在临时目录生成
[四粒子快照](_snapshot.py)，并打印路径供检查，不需要下载模拟数据。

| 示例 | 运行后检查什么 |
| --- | --- |
| [save_results.py](save_results.py) | 保存 10 个太阳质量的总质量。重开 SQLite 数据库后，读取已保存的选择与晕测量，无需重新加载粒子。 |
| [follow_branch.py](follow_branch.py) | 导出 SubLink 演化史时保留快照 97 的缺口。两个批次复用同一个快照。 |
| [compare_galaxies.py](compare_galaxies.py) | 按红移对齐两条演化史，绘制并合树，测量合成星系与图像的形态。 |

```sh
uv run --no-sync python examples/save_results.py
uv run --no-sync python examples/follow_branch.py
uv run --no-sync python examples/compare_galaxies.py
```

三个脚本依次对应旧路径 `docs/database_quickstart.py`、`docs/branch_quickstart.py` 和
`docs/galaxy_quickstart.py`。示例中的成员关系和红移仅用于演示。

## 测量丝状结构的剖面与流率

运行 `uv run --no-sync python examples/filaments.py`。[合成圆柱](filaments.py)示例
从密度场提取脊线，匹配另一种示踪物，再核对纵向输运和侧向吸积。
[测量指南](../docs/filaments.zh-CN.md)说明几何误差、面积和方向约定。

## 在周期物质场上分类

运行 `uv run --no-sync python examples/cosmic_web.py`。[周期盒示例](cosmic_web.py)
回放两个张量场共用的一次沉积，核对四类环境并比较自旋与纤维的夹角。
[宇宙网指南](../docs/cosmic_web.zh-CN.md)介绍网格覆盖范围、物理单位和平滑尺度。

## 比较暗晕边界

运行 `uv run --no-sync python examples/splashback.py`。[示例](splashback.py)先恢复已知的截断密度模型，
再用另一组偏心轨迹测量首次远心点。[暗晕边界指南](../docs/splashback.zh-CN.md)介绍采样检查和主分支研究流程。

## 在固定测点比较引力

构建原生扩展后运行 `uv run --no-sync python examples/gravity_solvers.py --threads 2`。
[示例](gravity_solvers.py)生成单位立方体，用直接求和检验孤立树和 FMM。
随后把同一立方体看作完整周期分布，用直接 Ewald 求和检验两种屏蔽核树遍历和三种网格分裂算法。
再单独构造余弦密度波，将纯 PM 的势和加速度与解析解比较。
示例还检验跨盒平移、目标与源行匹配，以及固定历元下的物理单位。
参见[求解器指南](../pynbodyext/gravity/README.zh-CN.md)。

## 选择并验证势模型

运行 `uv run --no-sync python examples/adaptive_potential.py --output .cache/abe-demo`。
[示例](adaptive_potential.py)用解析真值比较两种球谐基底，重放获选模型后再决定是否积分。
另选新目录并加 `--particles` 可检验软化的有限粒子场，未达标时参阅
[指南](../docs/adaptive_potential.zh-CN.md)。

## 区分速度变化和参考势变化

用 `uv run --no-sync python examples/actions_and_migration.py` 运行[示例](actions_and_migration.py)。比较 250 Myr 后能匹配的 31 颗恒星，其中四颗受到人为施加的方位速度变化。参阅[迁移指南](../docs/migration.zh-CN.md)，检查两端质量和圆速度曲线变化的影响。

运行 `uv run --no-sync python examples/action_sections.py`，用[截面面积](action_sections.py)核对精确作用量。[作用量指南](../docs/actions.zh-CN.md)解释哪些闭合曲线可以衡量通常的轨道振荡。

## 重建引力势并积分轨道

[orbits.py](orbits.py) 拟合一个合成三轴星系，读回势模型并积分 24 条测试粒子轨道。
运行 `uv run --no-sync python examples/orbits.py --output .cache/orbits-demo`，
将系数、频率表和频率图写入新目录。已构建原生引力模块时，可加 `--direct`
检查初始加速度。混合分量和旋转参考系的用法见[轨道指南](../docs/orbits.zh-CN.md)。

## 固定势下的轨道叠加

[倾斜圆环](schwarzschild.py)用独立相位生成目标，从一幅图恢复轨道权重，再检验另一视角。选取新目录，运行 `uv run --no-sync python examples/schwarzschild.py --output .cache/rings --convergence`。见[动力学假设和可识别性](../docs/schwarzschild.zh-CN.md)。

对具有已知稳态分布的三轴示踪体，运行 `uv run --no-sync python examples/schwarzschild_rotating.py --output .cache/rotating`。[旋转势示例](schwarzschild_rotating.py)用独立视角比较密度、速度矩与速度直方图拟合。

## 区分形变与气体输运

构建原生引力扩展后，运行 `uv run --no-sync python examples/tensor_virial.py --output .cache/virial`。
[示例](tensor_virial.py)在新目录中写入一张图和一份 NPZ。用旋转棒检查时间采样，给恒星和暗晕共用引力求解，再用穿过固定体积的气流检验表面应力和通量导数。[张量维里分析](../docs/tensor_virial.zh-CN.md)说明参考系、误差和缺测标记。

## 测量引力矩并检查时间采样

构建原生引力扩展后运行 `uv run --no-sync python examples/torque_budget.py --output .cache/torque-demo`。
[示例](torque_budget.py)测量气体所受力矩的有符号二维分布和每个圆环的总力矩。
第二个实验与软化双体系统的解析时间积分对照。[指南](../docs/torque.zh-CN.md)
介绍测量单位和瞬时率与已记录累计量的区别。

## 分恒星群追踪超额质量

[phase_space.py](phase_space.py) 改变固定恒星样本的速度尺度，并加入一个冷成分。
运行 `uv run --no-sync python examples/phase_space.py` 检验相体积的八倍变化。
[混合诊断指南](../docs/phase_space.zh-CN.md) 介绍参考质量、缺失 ID 和轨道选择。

## 比较恒星运动学成分

[stellar_maps.py](stellar_maps.py) 对合成星系测量一次，输出总览、双视角对比、光度加权图、联合分布和彩色叠加图。请使用新的输出目录。详见[单位、掩膜与收支](../docs/stellar_maps.zh-CN.md)。

```sh
uv run --no-sync python examples/stellar_maps.py --output .cache/stellar-figures
```

## 从单个快照测量恒星棒

[stellar_bars.py](stellar_bars.py) 在四个圆环上放置 32 颗恒星，另加入一个气体粒子。
恒星棒长度为 3.5 kpc，峰值环的模式速度为 30 km/s/kpc。将它与 Dehnen 固定窗及
整个恒星样本的惯量主轴转速比较，再用已保存的列重新测量形态。
[估计方法指南](../docs/agent/bars.zh-CN.md)解释了三种转速为何不同，以及自动搜索为何报告粒子不足。

```sh
uv run --no-sync python -X utf8 examples/stellar_bars.py
```

## 对比两期星系盘并放大旋臂

[particle_observations.py](particle_observations.py) 对比逐粒子配色、恒星叠加图与两张有限 SPH 视线测量图。运行 `uv run --no-sync python -X utf8 examples/particle_observations.py --output .cache/particles.png`。另见[远程预览与分块指南](../docs/particle_rendering.zh-CN.md)。

[imaging_panels.py](imaging_panels.py) 使用合成的三维气体盘，无需快照。
`epochs.png` 比较两个时刻的面密度和密度加权视向速度，每列共用一根色条。
`zoom.png` 在同一块 5 kpc 见方的区域对比 250 pc 原图像素与 50 pc 重新采样。
见[面板与配准](../docs/observation_panels.zh-CN.md)。

```sh
uv run --no-sync python examples/imaging_panels.py --output-dir .cache/imaging-panels
```

## 左侧一张大图，右侧两张局部图

[panel_mosaic.py](panel_mosaic.py) 只测量一次合成星系盘。右侧两张 6 kpc 见方的局部图
沿用原图的 50 pc 像素。`mosaic` 中的 `main` 跨越左侧两行，`cb` 占据最下方一整行。
`cbar_axes={"main": "cb"}` 将共享色条放在这一行。在 `paper_geometry` 中按英寸调整
小图边长、间距和色条高度，函数会将它们换算成 `figsize` 和 `gridspec_kw`，让各图外边缘对齐。

```sh
uv run --no-sync python examples/panel_mosaic.py --output .cache/panel-mosaic/left-large.png
```

## 在同一视场中分区展示四个物理量

[box_plot.py](box_plot.py) 用 `viz.partition` 指定每个像素显示四张图中的哪一张。
从上往下编辑 `REGIONS` 即可改变分界线。每根色条绑定到自己的图层，`bounds` 按主轴比例定位。
[partition_layouts.py](partition_layouts.py) 将这种分区与四象限、圆形中心两种布局并排比较。
圆形区域使用与图像 `[y, x]` 顺序一致的 `labels`。GridSpec 提供三套原生绘图轴和四根外置色条。
两个脚本默认使用同一组合成场，无需下载数据。

```sh
uv run --no-sync python examples/box_plot.py --output .cache/partition/box.png
uv run --no-sync python examples/partition_layouts.py --output .cache/partition/layouts.png
```

使用真实模拟时，将下方快照前缀替换为本地路径。[测量脚本](_box_maps.py) 读取一份新的
TNG 格式快照，平移坐标并按周期边界包裹，再用 `sph_render` 投影整个模拟盒。D、G 是暗物质
和气体面密度，T、B 是按质量加权的气体温度和磁场模长。示例假设原始磁场模长乘以
`2.6e-6` 后的单位为 `G h/a²`。请按模拟设置核对换算系数和平移量。

传入 `--snapshot` 时，`box_plot.py` 使用 `sampling="pynbody"`。温度和磁场投影的有效权重
相同时，两者共用质量分母。`--workers 4` 允许最多四个独立的场投影并行执行，`--workers 1`
采用串行计算，每幅图内的粒子顺序保持不变。可用 `--cache .cache/sph` 保存经过校验的平滑长，
方便以其他分辨率重新投影同一组粒子。仅调整布局时，两个脚本都能用 `--bundle` 读取保存的
数组，无需重读快照。

```sh
uv run --no-sync python examples/box_plot.py --snapshot output/snapdir_099/snap_099 --resolution 1000 --workers 4 --cache .cache/sph --save-maps .cache/partition/maps.npz --output .cache/partition/box.pdf
uv run --no-sync python examples/partition_layouts.py --bundle .cache/partition/maps.npz --output .cache/partition/compare.png
```

## 从模拟盒逐级放大到中心星系

[zoom_panels.py](zoom_panels.py) 用一张 3 × 4 的 `mosaic` 排布四张面密度标量图
和两张已着色的恒星光图，只对标量图拟合对数色标。`grid.connect` 连接橙色选框
相对边上的角点，并绘制两个白色暗物质晕圆圈的外公切线。默认运行时使用合成
数据和示意质量标注。

```sh
uv run --no-sync python examples/zoom_panels.py --output .cache/zoom/panels.png
```

使用 TNG50 局部加密模拟快照时，请先核对[测量脚本](_zoom_maps.py)中的盒坐标平移量
和目标选区。橙框标出选取的长方体。更宽的 5 cMpc/h 视场以更细的采样间距重新投影同一
薄层。晕半径对应宇宙平均物质密度的 200 倍。星系群面板标注该半径八分之一以内的
恒星质量、气体质量和黑洞粒子动力学质量。无尘 I/V/U 恒星光图排除形成尺度因子非正的
风粒子。50 物理 kpc 的视场沿中心 5 物理 kpc 内各粒子单位角动量的平均方向正视，
优先使用气体，保留整体运动。

六张图默认都按全分辨率投影。传入 `--snapshot` 时，可加 `--approximate` 让局部放大图、
暗物质晕和两张恒星光图沿用此前的多级近似采样。全盒和薄层图始终使用全分辨率。两种模式
选择相同的粒子，局部放大图和暗物质晕均保留原有的视线深度限制。薄层选区的索引数组只在
同一平移坐标系内复用。新快照生成的 NPZ 记录 `approximate` 标志。`--bundle` 可直接回放
保存的图像和几何信息，也兼容没有该标志的旧文件。

```sh
uv run --no-sync python examples/zoom_panels.py --snapshot output/snapdir_099/snap_099 --resolution 1000 --save-maps .cache/zoom/maps.npz --output .cache/zoom/frame.png
uv run --no-sync python examples/zoom_panels.py --snapshot output/snapdir_099/snap_099 --approximate --output .cache/zoom/approximate.png
uv run --no-sync python examples/zoom_panels.py --bundle .cache/zoom/maps.npz --output .cache/zoom/frame.pdf
```

## 在同一张旋涡星系盘上比较配色

安装 `image` 扩展后，可固定色标范围[比较四种密度配色](viz_colors.py)，同时查看速度和方位角。来源见[配色指南](../docs/plot_colors.zh-CN.md)。给 `viz_explore.py` 或 `viz_arepo.py` 传入 `--colors examples/colors.json` 即可[共用配置](colors.json)。

```sh
uv run --no-sync python -X utf8 examples/viz_colors.py --output .cache/colors.png
```

## 旋转星系盘并保存相机

[viz_explore.py](viz_explore.py) 生成倾斜的星系盘，将面密度图与速度图联动，并验证保存的视角。详见[交互操作与物理约定](../docs/interactive_observations.zh-CN.md)。

```sh
uv run --no-sync python examples/viz_explore.py --output disc.png --recipe view.json
uv run --no-sync python examples/viz_explore.py --replay view.json --output replay.png
```

## 星系跟拍与相机运动

安装 `store` 扩展后，可以[自动跟拍合成星系盘](viz_tracking.py)，无需下载模拟数据。
上排展示固定视野，方框标出下排相机的拍摄范围。相机跟随主分支 Study 测得的质心。
脚本将三个快照的质心与按 SubLink 目录坐标查得的中心、按粒子 ID 追踪的示踪粒子位置
进行比较，再从临时数据库读取已保存的 Bin3D 体数据。

```sh
uv run --no-sync python examples/viz_tracking.py --output tracking.png
```

要在连续 121 个时刻[拍摄合成旋涡星系](viz_tracking_movie.py)，请将含 libx264
的 FFmpeg 加入 PATH。脚本在每个物理时刻加载一个三维网格，分别用固定相机和
沿 SubLink 主分支跟拍的相机投影。

```sh
uv run --no-sync python examples/viz_tracking_movie.py --output tracking.mp4
```

[合成体数据的移动视角](viz_timeline.py) 示例无需下载数据。上方的科学图测量三个
物理时刻，下方五帧 RGB 含两个线性过渡帧。脚本将每个实际快照的渲染与同时
输出科学图和 RGB 的观测结果进行比较。

```sh
uv run --no-sync python examples/viz_timeline.py --output timeline.png
```

## 合成 X 射线面亮度

[三能带示例](viz_xray.py)需要本地 APEC v3 表和物理中心坐标。温度、适用范围及理想光子计数见[相机指南](../docs/xray_maps.zh-CN.md)。

```sh
uv run --no-sync python examples/viz_xray.py snapdir_099 apec_emissivity_v3.h5 --center 1000 2000 3000 --output gas-xray.png
```

## 渲染 AREPO 快照

在周期宇宙学快照中[绘制气体运动学图](viz_arepo.py)。将示例目录、中心坐标（物理 kpc）
和整体速度（km/s）替换为自己的数据。相机沿 `--normal` 方向观察，`--north` 的投影朝上。
脚本检查筛选范围外的 Voronoi 生成点是否会影响相机覆盖的立方体，再绘制气体面密度、
平均视向速度、视向速度弥散和每条射线上首个最高密度单元的穿越段中点深度。

```sh
uv run --no-sync python examples/viz_arepo.py snapdir_099 --center 1000 2000 3000 --bulk 0 0 0 --normal 0 -1 0 --north 0 0 1 --width 22 --resolution 401 --output gas.png
```

添加 `--tiles gas.h5` 可将六张科学量地图写入一个新文件。用 `viz.TileBrowser("gas.h5", "sigma_v")` 浏览视向速度弥散。

在 AGORA 气体子区域[比较自然邻居与 DTFE](viz_interpolation.py)。上排在相对恒星坐标
中位数 z = 0 处采样密度，下排对守恒密度网格做投影并校验回收的总质量。
建议完整示例使用原生扩展。裁切区域会形成新的物理边界。

```sh
uv run --no-sync python examples/viz_interpolation.py testdata/arepo/agora_100.hdf5 --output interpolation.png
```

在 AGORA 恒星 z 坐标中位数处[检查 Voronoi 切片](viz_mesh.py)。中心射线比较同一批气体单元的原始值与梯度重建值。
反距离加权图用于诊断，可能改变积分得到的质量。

```sh
uv run --no-sync python examples/viz_mesh.py testdata/arepo/agora_100.hdf5 --output mesh.png
```

用同一台相机[观测 AGORA 气体盘](viz_observation.py)。将面密度、密度加权视向速度
和线性 RGB 保存到 SQLite 与 HDF5。重新打开后，比较施加 450 pc PSF 后的
Gini 与配方重放结果。请使用 `store` 扩展和新的输出目录。
详见[可视化指南](../pynbodyext/viz/README.zh-CN.md)。

```sh
uv run --no-sync python examples/viz_observation.py --output agora-observation
```

[render_volume.py](render_volume.py) 读取 `testdata/arepo/agora_100.hdf5`，
对比面密度投影和按视向速度着色的有序体渲染。单位和视角选项见[体渲染指南](../docs/volume_rendering.zh-CN.md)。

```sh
uv run --no-sync python examples/render_volume.py --output agora-volume.png
uv run --no-sync python examples/volume_posts.py --output agora-posts.png
```

[volume_posts.py](volume_posts.py) 在相同倾角和物理尺度下比较两种气体柱密度。
左图对 CIC 网格做平滑，中图重放直接 Voronoi 投影，右图对示意性的速度着色图
应用 PSF 和各通道增益。两种柱密度估计采用不同的密度场，小尺度结构会有差异。

## 环绕 Voronoi 单元

[animate_volume.py](animate_volume.py) 直接追踪同一快照的全部气体生成点，按相机顺序逐帧输出。
导出 MP4 需将支持 libx264 的 FFmpeg 放入 PATH。没有编码器时，可在运行 Voronoi 示例后
使用[轨迹指南](../docs/volume_rendering.zh-CN.md#逐帧生成环绕动画)中的第一段代码。

```sh
uv run --no-sync python examples/animate_volume.py --frames 144 --fps 24 --workers 5 --output agora-orbit.mp4
```

[evolve_volume.py](evolve_volume.py) 在同一视角下渲染梯度重建的气体和经前景吸收的星光。
先用一份快照试运行，再传入同一次模拟的[多个快照](../docs/evolving_volumes.zh-CN.md)查看时间演化。

```sh
uv run --no-sync python examples/evolve_volume.py testdata/arepo/agora_100.hdf5 --output agora-joint
```

[render_stellar_dust.py](render_stellar_dust.py) 使用质量守恒的 Voronoi 重建，
对比恒星族的本征光度与消光后的光度。请先核对[模型假设及星族表范围](../docs/conservative_starlight.zh-CN.md)。

```sh
uv run --no-sync python examples/render_stellar_dust.py testdata/arepo/agora_100.hdf5 --width 512 --output agora-ssp
```

## 分解恒星成分并跟踪归属

运行 `uv run --no-sync python examples/stellar_decomposition.py` 复现[双快照示例](stellar_decomposition.py)。
示例用全部质量建势，筛选盘恒星，检查星龄和两端的质量收支。[方法指南](../docs/stellar_decomposition.zh-CN.md)介绍条件概率和重新分类的判别。

## 比较两个波段的投影结构

运行 `uv run --no-sync python examples/photometric_decomposition.py`。
[示例](photometric_decomposition.py)预测两种探测器响应，在相同噪声实现上比较纯盘
和核球加盘，核对孔径内的光度占比。见[指南](../docs/photometric_decomposition.zh-CN.md)。

运行 `uv run --no-sync python examples/photometric_calibration.py`，
在带掩膜的相关高斯场中[搜索两个棒角度](photometric_calibration.py)，
用独立对照验收并估计条件 bootstrap 区间。加 `--figure calibration.png`
绘制残差和检出阈值。见[检出校准](../docs/photometric_calibration.zh-CN.md)。
