# ADR-056 · 模拟成像与 Matplotlib 绘图

[English](0056-simulation-imaging-and-figures.md) · SPIKE-0007 · [验证记录](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0007/handoff.md) · [议题 #118](https://github.com/wx-ys/pynbody-extras/issues/118)

**已接受 · 2026-12-23**，实施见 FEAT-0068。
维护者同意分层顺序、唯一一条延迟绘图导入和像素坐标约定。开发期允许移除旧实现子模块路径。
保留常用包级导出和测量身份。历史 Python pickle 和已迁移文件的旧导入路径不保证兼容。

## 决策

保留 `pynbodyext.viz` 用户入口，按**已经测得的图像**划分职责。
模拟分析可以止于取数组，也可以保存数据或继续做 PSF 卷积。绘图可以只用保存下来的值，
无需快照、射线追踪或计算器求值。例如，正交相机覆盖 40 × 20 kpc，采样 800 × 400，
两个方向均为 50 pc/像素。改变画布大小或导出 DPI 不影响这个尺度。

```mermaid
flowchart LR
    P["选定粒子"] --> B["Bin2D 或直接 SPH"]
    B -->|Field2D.image| I["ImageData"]
    P -->|三维沉积| V["体网格"]
    V --> C["Camera + View"]
    M["Voronoi 或叶网格"] --> C
    C --> O["Observation"]
    O -->|科学图或波段| I
    A["数组与边界或已存图像"] --> I
    I --> D["data[y, x] 或数值处理"]
    I --> F["面板与图形对象"]
```

图中箭头表示数据流。输入 Calculator 时，求值之前只构建计划。
多输出的 `Observation` 还记录相机和投影定义。涉及世界坐标、探测器联动或回放时要保留它。

### 同一张图怎样接收不同算法的结果

下面使用**当前接口**，假设气体样本已选好且处于同一坐标系。
[可运行的对照算例](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/SPIKE-0007/zh-CN.md)给出了输入。

```python
bins = (x @ y)(gas)
maps = {
    "Binned": viz.image(bins, key="mass.sum.density"),
    "SPH": viz.image(bins.sph_render(wrap=False)["mass.density"]),
}
request = viz.view(camera).integral("rho", name="column")
scene = viz.scene(gas).voronoi(fields=("rho",))
obs = scene.observe(request)
maps["Voronoi"] = obs.image("column")
array = maps["Voronoi"].data
grid = viz.panels(maps, shared=True, unit="Msol kpc^-2")
```

共用色标要求物理量和单位可比。是否使用同一批粒子、相同深度、相同取样方式以及是否空间配准，仍需分别核实。

## 1 · 哪些设置决定数组的值

| 输入与归属 | 几何与统计量 | 输出 |
| --- | --- | --- |
| [BinND](../../pynbodyext/calculate/bins/README.zh-CN.md) | 由选定的轴和边界决定成员。允许非均匀轴和非空间轴。只有两个空间轴上的总量除以面积才具有面密度含义。 | `Field2D.image` 或 `MapJob.image` 得到 `ImageData` 或 `ImagePlan`。三维场用三个轴。 |
| [直接 SPH](../../pynbodyext/calculate/bins/sph_render.py) | 从实时分箱结果取得各不相同、等距且长度单位一致的空间轴。保留中心落在边界外但核覆盖网格的粒子。默认在格心取样，复现上游算法需显式选 `sampling="pynbody"`。 | 用 `sph_render.query` 合批，再适配选中字段。二维核投影本身没有相机深度裁剪。 |
| [笛卡尔沉积](../../pynbodyext/viz/scenes.py) | `viz.scene(gas).grid(method="sph", ...)`、NGP 或 CIC 先确定三维盒及网格间距。后续相机再定义探测器采样。 | 从三维场切片、投影或观测。两种分辨率分别保留。 |
| [共用射线](../../pynbodyext/imaging/volume/_observation.py) | 笛卡尔网格、Voronoi 单元和实测自适应叶网格提供有序穿胞段。沿程积分，或以“权重 × 路径长度”计算矩。同一批次复用穿胞结果。 | `project` 给出单张图，`observe` 给出具名图和可选线性波段。叶网格继续只接受实测值。 |
| [辐射传递](../../pynbodyext/imaging/volume/transfer.py) | 气体发射、吸收和恒星前景消光依赖顺序。传递参数影响线性波段和请求签名。 | `RenderResult` 或具名线性通道。不透明度不能截断标量积分。显示拉伸放在最后。 |

保留[加权查询契约](0054-weighted-query-contract.md)。粒子 `p50` 沿用历史插值，
粒子 `icdf50` 和视线 `p50` 分别对各自的分布取逆。按字段保留有效样本和零分母的处理规则。
执行前拒绝不支持的组合。粒子斜投影需要显式坐标变换和选区，也可先构造三维场再用相机。
不能从二维分箱推断有限深度，也不能只保留可见矩形内的 Voronoi 生成点。

- `Camera` 负责中心或观测者位置、法向、北向、投影方式、宽度或角视场、深度、
  适用的近端距离和 `(nx, ny)`。`View` 负责输出名、字段、权重、统计量、矢量和可选传递函数。
  沿用现有[相机](../../pynbodyext/util/camera.py)和[观测请求](../../pynbodyext/calculate/bins/observations.py)。
- `ImageData` 存放 `(ny, nx)` 标量数组、边界或范围、坐标轴与数值的单位、标签、换算上下文和操作历史。
  分箱方向按类型转换一次，方形网格的掩码也一样。原始图像数组默认按行排列。显式边界优先。
  分别保留 NaN、字段覆盖率、渲染覆盖率和透射率。裸数组无法证明世界坐标配准。
- PSF、噪声、平滑、重采样和图像测量留在数据侧。直接处理数值和绑定 Post 共用同一套函数。
  修改显示样式不能影响科学数组或计算器签名。

## 2 · 怎样排图与放大

按职责拆分现有[面板](../../pynbodyext/viz/_panels.py)和[图层](../../pynbodyext/viz/layers.py)。
`plot.panels` 包接收具名实测图像。`viz.panels` 适配观测、分片窗口和图像映射，
校验相机配准后委托绘图。保留 `Panel.ax`、`Panel.artist`、`PanelGrid.axes` 和调用者传入的坐标轴。
面板中只有显式的 `link_ray` 可以查询传入的数据源。

| 模块 | 职责 |
| --- | --- |
| `plot.panels.layout` | 面板标识与字段名分开，允许同一字段出现两次。接受命名坐标轴或自动排布。保留用户指定的范围、标签和反向轴。 |
| `plot.panels.scales` | 按组解析 `MapStyle`、显示单位和色限。用每张图自己的宇宙学上下文换算。组内共用拟合好的归一化对象和色图，色条绑定实际绘图对象。`shared=True` 表示全部一组。 |
| `plot.panels.layers` | 轴标签、刻度、文字、比例尺、圆孔径、方框、等高线和屏幕矢量。规则网格用 `imshow`，非均匀网格用 `pcolormesh`。返回 Matplotlib 对象。 |
| `plot.panels.insets` | 用 `Axes.inset_axes` 创建插入坐标轴或接受已有轴，显示局部范围，在母图标出对应区域并连接两轴。默认继承母图色标。 |
| `viz` 适配器 | 用记录的相机投影三维标记，校验单位和边界，换算分片索引，管理交互查询、录制和预览的生命周期。 |

**排布接口**。两行对应两个时刻，两列对应两种物理量。
`early` 和 `late` 是由实测 `ImageData` 组成的映射，独立绘图入口无需计算器。
每组按面板标识列出可比的图像，共用一根色条。绘制前拒绝重复分组、单位不相容或组内样式冲突。

```python
from pynbodyext.plot.panels import draw

grid = draw(
    {"s0": early["column"], "v0": early["velocity"],
     "s1": late["column"],  "v1": late["velocity"]},
    ncols=2, scale_groups=[("s0", "s1"), ("v0", "v1")],
)
grid["s0"].scalebar("5 kpc")
grid["s0"].aperture("1 kpc", center=(0, 0))
grid["v0"].ax.tick_params(direction="in", top=True, right=True)
```

区分三维世界坐标、二维探测器坐标、像素索引、轴内相对坐标和整图相对坐标。
物理圆和比例尺要求长度轴配准、单位一致且投影适用。比例尺要检查当前**可见**宽度。
仅凭形状或边界数值一致无法确认朝向。

**放大与重新采样**。另取 40 × 20 kpc 视场，设 `scene` 是覆盖该区域且带 `rho` 密度场的实测体数据场景。
第一张插图复用母图像素，第二张在绘制前显式向原始场景请求更密的采样。

```python
parent = viz.Camera((0, 0, 0), (0, 0, 1), (40, 20), 12, (800, 400))
request = viz.view(parent).integral("rho", name="column")
obs = scene.observe(request)
roi = (2, 6, -3, -1)                 # xmin, xmax, ymin, ymax in the parent
panel = viz.panels(obs)["column"]
panel.inset(roi, bounds=(.05, .62, .35, .30), indicator=True)

detail = scene.observe(request.subview(roi, resolution=(400, 200)))
panel.inset(roi, bounds=(.60, .05, .35, .30), detail=detail, indicator=True)
```

`bounds` 使用轴内相对坐标 `(left, bottom, width, height)`。
`subview` 接受母相机坐标，裸长度按 kpc 解释。若改过显示单位，先换算区域。
对同朝向的正交子相机，中心平移 `4 × horizontal − 2 × vertical` kpc，
保持深度和原始方向参数，宽度改为 `(4, 2)` kpc。采样变为 10 pc/像素。
子图局部范围是 `(−2, 2, −1, 1)`，母图指示框仍画在 **roi**。
`viz` 面板保留所选输出的定义，核对字段、统计量、权重、矢量、相机和覆盖范围，
换算单位后把子图和两个矩形交给 `plot`。调用者负责保证数据源和坐标系一致，
脱离数据源的观测无法证明二者同源。改变朝向或使用径向镜头时，拒绝自动建立矩形对应关系。

| 改动 | 允许的工作 |
| --- | --- |
| 配色、刻度、标注、DPI 或仅放大显示 | 复用已有数组。无需新射线或文件读取。 |
| 显式改变 `read_tiles` 窗口或层级 | 读取已存样本。保留完整相机、偏移和步长以响应点击。抽样预览继续标为预览。 |
| PSF 宽度或噪声种子 | 从输入图像重新执行该操作及其下游步骤。 |
| 数据源、坐标系、相机、采样、权重或统计量 | 构建新科学请求，复用仍然有效的几何结构，沿用已有配方和缓存规则。 |

## 3 · 计算和导入层迁移

**依赖层级**从低到高排列，省略无关层。

```text
util  <  imaging  <  plot  <  calculate  <  properties  <  …  <  viz
```

| 迁移前归属 | 去向与边界 |
| --- | --- |
| `util.camera`、`util.rays` | 几何与共用射线运算继续位于两类调用方下层。在这里增加正交子视场的纯几何计算。 |
| `plot.image` | `ImageData`、数组对齐、单位文本、`ImageOp`、操作注册表和数值处理移到 `imaging.image`。Matplotlib 绘制、配色注册、`MapStyle` 和 RGBA 合成留在 `plot.image`。 |
| `plot.volume` | 穿胞、重建、插值、归约、星气传递和线性结果一起移到 `imaging.volume`。通过数组与几何或小型协议传参。仅供显示的帧绘制留在 `plot`。 |
| `calculate.bins` | 保留 BinND 成员、SPH 查询、查询缓存、实测记录类、`View`、Post 和 Plan。将 `image_type()`、`_volume_plot()` 调用方、掩码、投影和[值工厂](../../pynbodyext/calculate/bins/_visual_values.py)改接数值层。`BinPlotMixin` 继续按需调用绘图。 |
| `properties` 和 `viz` | 粒子测量与物理输入留在各自模块。调整测光、叶网格、分片等数值调用方。源选择、直接求值与配方分派、存储和交互控制留在 `viz`，入口延迟导入显示功能。 |

继续使用现有 EvalEngine 和 [Post 契约](0033-bin-measurements-and-posts.md)，
保持[计算器内部顺序](../../tests/test_layering_contract.py)。
`plot` 和 `imaging` 禁止在运行时导入 `calculate` 或 `viz`，函数内部导入也算。
把数值实现直接移到 `viz` 会颠倒上述依赖。

**绘图兼容性。** 现有代码无需预先导入 `plot` 就能绘制分箱图像。
把带类型的轻量显示方法和已注册的 `DisplayOps` 放入 `imaging._display`，
仅允许该模块在显式绘制、颜色映射或合成时延迟导入 `plot._adapters`。
`AdaptiveMap.display`、`ProcessOps.compose`、`RenderResult.draw` 和传递函数色名解析也走这唯一入口。
纯数值归一化、`repr` 和 RGB 三元组回放保持独立。在[分层契约](../../tests/test_package_layers_contract.py)
中逐条记录并验证该导入及产生的延迟循环。禁止启动时导入、按包整体豁免或用字符串动态导入绕过检查。
仅在用户先导入 `plot` 时注册绘图能力会破坏旧调用。

迁移前导入 `calculate` 不加载 Matplotlib，导入 `viz` 会加载 Matplotlib，但不会加载 pyplot 和 SQLAlchemy。
导入 `viz` 和执行标量成像时也不加载 `plot` 或 Matplotlib。
用新进程验证两种导入顺序。保持唯一的 `OPERATIONS` 注册表和一次[视图就绪通知](../../pynbodyext/util/_image_views.py)。
第 3 步移动类时，同步迁移 `image_type()`、`_install_post_view`、注解注册和 `image_views.ready()`，
否则原有回调可能重新加载 `plot`。验证导入计算层之前已创建图像的 `.post` 和外部 `ImagePost` 子类。

### 兼容性与分阶段验收

1. **固定迁移前的基准。** 在移动定义前留存旧配方 JSON 和完整哈希、内联载荷、HDF5 产品、
   检索摘要、公开导出、图形对象范围及启动和延迟导入图。
2. **先提取绘图功能。** 让现有面板委托新的布局和色标代码，验证归一化对象、已有坐标轴、
   非均匀边界和分片点击结果不变。重画时一旦追踪射线就让测试失败。插图和分组色标单独提交。
3. **先移图像值，再移体渲染内核。** 首次迁移时声明 `imaging` 层和精确许可的导入边。
   保留 `plot.image` 和 `plot.volume` 的包级名称，重新导出相同对象。测试 `__all__`、类型提示、插件注册、
   原生与回退分派。实现扫描及替换内核的测试要指向新定义，防止覆盖丢失。
4. **切换其余计算器和入口导入。** 比较直接求值、绑定、分片和恢复结果。
   保留 `signature_name`、Post 标识与版本、相机配方元组、View 字典以及 `view_v1` 内的标量 v1 和矢量 v2。
   `value.as_volume` 仍绑定 `BoundPost`，`value.volume_plan` 仍绑定 `VolumePlan`。
   保留编码标签、波段顺序、同名科学图优先规则和固定版本读取。
   [Measurement](../../pynbodyext/calculate/store/measurements.py) 的键包含类路径，
   `Observation`、`VolumeData` 和 `VoronoiData` 的定义留在原处。断言恢复后的确切类型和方法。
   仅重新导出无法修复缺失的记录键。
5. **单独评审可见变化。** 对无显式边界的图像，统一为 `[0, nx] × [0, ny]`，中心为 `i + 0.5`。
   这会使现有单图的默认坐标平移半个像素。保留显式范围，说明怎样用
   `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` 指定旧范围，并联测等高线、
   放大和点击。每次运行时迁移都做仓库检查和全量测试。

每个阶段应能独立退回上一个适配器。签名、单位、配准或数值有差异时暂停切换。
通过等价验证前保留旧读取器和实现。本决策不涉及重写存量文件、修改原生 ABI、增加依赖或安排移除旧接口。

## 参考与替代方案

参考 yt 的 `642a8cfd0` 版本，采用
[FixedResolutionBuffer 的显式采样范围和尺寸](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/fixed_resolution.py#L166-L223)、
[区分数据更新与重画](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/_commons.py#L109-L141)
及[明确标注坐标系](https://github.com/yt-project/yt/blob/642a8cfd0a2db6d709092236b5760e4f5620dd23/yt/visualization/plot_modifications.py#L229-L276)的做法。
再增加一套字段缓存会与 Calculator 的复用机制重叠。动态注入标注方法会削弱类型提示。
万能的 `render(method=...)` 会掩盖粒子、核与射线段的取样差异。因此保留各条测量路径，共用实测图像接口。

本决策调整 [ADR-033](0033-bin-measurements-and-posts.md)、
[ADR-039](0039-cartesian-volume-rendering.md) 和 [ADR-044](0044-volume-posts-and-multiband.md)
中的数值实现归属。继续遵循[场景边界](0045-visualization-and-field-storage.md)、
[共用射线](0046-shared-rays-and-camera-time.md)和[交互观测规则](0055-interactive-observations.md)。
