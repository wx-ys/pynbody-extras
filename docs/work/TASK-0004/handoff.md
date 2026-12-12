# TASK-0004 · Progress / 进度

## 2026-12-12 · Baseline

The original checkout retained 120 local file changes above 244b2af. Compared all paths and ordered added/deleted lines with GitHub merge 659bb75. Local baseline 530e160 is an isolated mirror, excluded from the implementation range. The original Git metadata is read-only. Use only commits after local/pr61-baseline for integration.

工作树以本地文件镜像为基线。合入时只取基线之后的提交。原工作区保持不动。

## 2026-12-12 · Selection replay

Two failing decode-count cases. One untracked load now reads the spec once (was twice). A tracked run reads three times (was four), preserving fresh preflight, begin and finish validation. Both reuse the validated pair within one read. No cross-transaction cache. Checked all get_selection callers and detached-object behavior. The four ORM and selection suites passed 166 non-data tests.

同一次查询保留已验证的定义和行，独立事务仍各自校验。普通加载解码两次降至一次，记录 Run 时四次降至三次。

## 2026-12-12 · Metadata browsing

The four-snapshot SQLite case took 18 SELECTs for a name, 9 for key iteration and 10 for an exact lookup. Each operation now takes one, preserving exact-key precedence, ambiguous names, simulation and parent filters. Handle properties still re-read live metadata. An explicit length hint can cause a separate read. Independent review checked detached fields and staging scope. Focused suites passed 116 tests with 3 optional skips and 1 deselection.

集合查询直接复用已读的身份键。四条快照按名查询从 18 次降至 1 次，保留实时属性读取和名称冲突规则。

## 2026-12-12 · Gravity

The old adapters had two solver construction sites. Both now call _prepare_gravity for source arrays, softening, kernel, construction options and target conversion. Potential and acceleration retain separate dispatch and output units. Independent review and 62 focused passes. A local differential probe matched bytes, units and snapshot ownership for 120 combinations of algorithms, targets, softening and options. Native tree option precedence remains pending.

加速度与势共用快照准备逻辑。120 组新旧对照的数值字节、单位和快照归属一致。树参数的优先级单独待审。

## 2026-12-12 · Input relationships

SQLAlchemy events exposed nine implicit relationship loads across catalogue registration, selection registration and two Run paths. _input_relations now owns the hierarchy and only detached inputs and selections request locations. Four SELECT counts fell from 5/13/5/10 to 3/11/3/7. Existing get_input/get_catalogue/get_selection stayed at 2/1/3. Independent review and six suites, 250 passed with two external cases deselected.

统一预取输入层级，四条写入路径共省去九次隐式查询，位置集合仍按需读取。

## 2026-12-12 · Image orientation

Three red cases counted 3/5/6 calls to as_image. After removing two wrappers and migrating composition and adaptive binning to aligned_values, the same cases count 2/2/4. Only plain, two-dimensional float ndarrays already in display orientation bypass conversion. An intermediate version changed error precedence for invalid signals without PowerBin. A regression covers that order. Independent review checked subclasses, masks and non-square arrays. All 532 focused cases passed.

合成与自适应分箱统一使用 aligned_values。保留 BinsArray 的轴方向、遮罩、形状和异常顺序。

## 2026-12-12 · Work-item tools

Three regressions caught missed escaped pipes, duplicate rows and different language ordering. All four commands now use the same ID vocabulary, path discovery and table conventions. The checker preserves row order and multiplicity. Reviewed both CLI forms and intentionally different metadata error policies. Five tests passed, including real temporary archive writes with only Git queries stubbed. The actual work index also passed.

四个命令共用编号、路径及表格规则。含竖线的标题不会漏记，重复行和顺序错位会触发验证错误。

## 2026-12-12 · Bound catalogue results

The read counter caught two Selection block reads during one alias, signature or calculator lookup. Results now consumes the validated binding on that call only. A changed binding fails on the next call. Independent unbound inputs keep their own validation, including the second membership check for concurrent registration. Verified two catalogues sharing a result and rejection after tampering. Reviewed by a second reader, 94 focused tests passed with one optional skip. Rechecked the ordinary fallback with the catalogue suite.

已绑定对象每次查结果只读一次成员索引，下一次仍检查损坏。未绑定目录的独立输入和并发登记校验保留。

## 2026-12-12 · Logger

The compact template originally appeared three times. The palette factory now supplies fresh defaults for initialization and replacement. Stream updates use set_format. Direct imports, compact reset on set_color and empty palettes were checked against the previous implementation. All 96 differential strings matched. Reviewed the isolated logger fixture and formatter lifetime. Three new logger tests passed.

统一颜色表与格式更新，兼容旧导入及颜色切换时恢复紧凑格式的行为。96 组输出逐字一致。

## 2026-12-12 · Runtime import graph

Red probes reproduced a missed runtime else, a parent-only edge for a named child, implicit assignment of unknown packages to root and an upward import hidden by lazy aliases. A Windows check also caught Database being mistaken for database.py. One case-sensitive scanner now covers both modes and all four boundary suites. Checked relative imports, class bodies, handlers, nested packages, TYPE_CHECKING, root exports, unknown layers and both dependency orders. Reviewed by two readers. All 16 boundary tests passed.

The graph covers explicit import statements. It excludes arbitrary dynamic lookups, implicit parent initialization and plugin callbacks. On this snapshot the 151 Python modules have 466 distinct internal startup edges and 562 including deferred imports.

导入检查统一解析子模块、惰性导出与运行时分支。启动时显式导入无环。动态属性、隐式父包初始化及插件回调不在静态覆盖范围。

## 2026-12-12 · Deferred dependencies

The initial cycle probes had no analyzer. The shared scanner now reports mutually reachable modules with --cycles and supports --eager for the startup check. Eighteen boundary tests pass. An independent exhaustive comparison against transitive closure covered all 65,536 directed four-vertex graphs, including self-edges and extra external imports. The inventory must shrink when a group disappears or splits. No production import direction changed.

含函数内导入时现有八组同层循环。记录现状以防扩散，清理时须同步缩减清单。按启动模式检查无环。

## 2026-12-12 · Archive boundaries

Five additional red cases showed that malformed rows could disappear in both languages, and that a noncanonical or mismatched ID reached Git. Verify identity before invoking Git or writing anything. Report the path and line of malformed table rows. Reviewed archive input, metadata and output handling against the monthly ledger contract. All 10 CLI tests passed using temporary ledgers.

两种语言同时损坏时也能定位错误行。归档前先核对规范编号和元数据，失败时保留原工作项。

## 2026-12-12 · Process-local bindings

The AST guard found two direct dictionary accesses in Database. The repository now owns installation of both its constructor bindings and the Database bindings. Construction still copies the supplied mappings. Database retains its different name and exception policy. An intermediate TypeError conversion changed the exception for an unhashable str subclass. A failing test and independent old/new comparison verified the correction, including exception causes. Rejected replacements preserve the old binding and warm cache. The final focused run passed 64 tests plus mypy and Ruff.

绑定字典由 AnalysisRepository 独占写入。保留构造参数复制、不同入口的校验、异常及重绑后的缓存检查。

## 2026-12-12 · Integration and review

- Verified all 264 target hunks from upstream commit 659bb75 against the isolated baseline. The 13 commits preceding this documentation update replayed cleanly using git am in a second worktree. The resulting Git tree ID matched exactly. Do not publish the local mirror commit.
- Windows, CPython 3.11.15, pynbody 2.8.0 and the existing CPython 3.11 native binary. The original checkout and external data were untouched. No make or g++ on PATH. Used the project interpreter to execute the Makefile checks directly. No native sources changed.
- Clean baseline fast run 2,114 passed. Final fast run 2,150 passed, seven optional pandas skips, eight deselected. The two slow distribution tests passed using cached build requirements in an isolated writable cache. The combined non-data run passed 2,152, with seven skips and six deselections. The existing empty ParamSum selection warning appeared on both versions.
- Unfiltered pytest stopped after 80 passes because the OSF proxy timed out. Neither external data package was available. No fixture or marker was changed to hide this limitation.
- Ruff with --no-fix, mypy (151 sources), sync_distribution_versions.py --check, uv lock --check, check_docs.py (52 active), whitespace and local documentation links were checked. The two quickstarts exercised reload, pinned history, a zero-load cache hit and a main branch with a missing middle point.
- See [the queue](en.md) and [the ownership map](../../design/architecture.md) before starting a new batch. Changes to numerical semantics, core architecture, import direction or stored contracts await separate review.

基线与上游合并内容逐块核对。仅使用基线之后的增量提交。两个独立工作树回放所得文件树一致。快速测试比基线多通过 36 项，另有 2 项打包通过。真实外部数据和 pandas 的覆盖仍待补齐。工作项留在 review。

## 2026-12-12 · Second pass and upstream history

Continue from `codex/architecture-review`. Its base is the actual PR #61 merge `659bb75`. The merge and the earlier mirror have identical tree IDs (`52a00e4ce40b71b4ca43597c5dfebaf002a04472`). Replaying the 14 earlier commits and seven follow-ups directly on the merge produced `35f9e20` with the expected tree `e23a55a653c9f2c5a39e353c5c9d0a3cd0ee692f`. The local mirror commit is absent from this branch. Do not combine the two histories.

后续使用 `codex/architecture-review`。新分支在真实合并点上逐条回放了前一轮 14 个提交和第二轮 7 个改进，完整文件树核对一致。旧分支仅供对照，无须再次合入。

### Catalogue and input reads / 目录与输入读取

- `2dfd017` removed a JSON decode of the newly captured membership and reduced complete adapter reads from two to one for halo registration with and without supplied particles. The existence check still runs independently. A damaged adapter fails on the next call. The automatic revision test pins the previous bytes and SHA-256.
- `1c69892` removed two sorts of 27,999 IDs in the capture probe. Capture and replay each apply the same rule with one local set. An initial two-set implementation increased peak memory when every particle had a distinct ID. The final rule removes covered IDs in place after checking cardinality. The test includes duplicate keys of equal length. Independent comparisons matched 160 serialization cases and 58,564 membership cases. For 300,000 synthetic integer entries the five-run median capture time fell from 65.36 to 31.71 ms on this machine.
- `c5c9d77` fixed four failing call counts. Input and halo representations read one live row each. Both catalogue shortcuts validate the inventory once per call, including when empty. A change to the default is visible on the next call.
- `35f9e20` fixed five cases of implicit relationship loading. For a path root, path selection, logical root and logical selection, SELECT counts changed from 2/5/4/7 to 2/4/2/4. Inline and referenced indices produced equal descriptions. Tests also check error precedence and caller rollback. The repository owns the read options, while each caller owns validation and error handling.

保留精确的成员顺序、修订字节和事务边界。登记目录不再反解刚生成的 JSON。登记晕时只读一次完整成员字段。独立复审发现两个集合会增加高基数目录的内存开销，最终改为在一个集合中核对覆盖范围。选择回放复用当前会话的身份层级，仍能检测损坏和回滚。

### Image processing / 图像处理

- `6604515` and `1692c3c` removed dense coordinate arrays, a second per-bin count and unnecessary full-grid temporaries. Five initial regressions exposed memory and count costs. The second memory probe failed before sparse painting. A solver stub that overwrites its capacities verifies that weighted statistics and signal remain correct with and without noise.
- Compared with `c2b3c21`, 32 real PowerBin combinations covered four statistics, non-square shapes, masks, noise, irregular axes and non-finite values. Eleven arrays matched byte for byte and both scalar statistics matched. With 9 selected pixels in a 512 × 768 grid, the median of three tracemalloc peaks fell from 18.76 to 6.39 MiB.
- `5c3ad51` reduced coordinate storage from 806 to 44 elements in the 13 × 31 regression. A 512 × 1024 example reduced the traced mask peak from 28.02 to 20.01 MiB. Review caught a temporary regression in total RGBA peak, resolved by releasing both masks before allocating RGB. The final composition peak was 84.07 MiB compared with 88.08 MiB. All 213 comparisons of masks, blends and compositing matched byte for byte. These are local traced allocations, not process memory limits.

分箱仅计算有效像素的坐标和回填值，每个分区只统计一次像素数。求解器可以改写自己的容量副本。32 组真实 PowerBin 对照和 213 组图像拼接对照一致。以上内存值均为特定样例的跟踪分配峰值。

### Remaining decision / 尚待决定

A four-particle snapshot with 1, 2 and 4 distinct halo IDs required 13, 16 and 22 SELECTs and 1, 2 and 4 immediate transactions, including on repeat registration. Batching these writes changes failure and retry semantics. The [review queue](en.md) records this separately from the completed read optimizations.

目录写入仍按单个对象提交。按页或整批写入会改变部分失败时的可见结果，已加入[待确认任务池](zh-CN.md)。

### Integrated verification / 集成验证

- Windows with CPython 3.11.15, NumPy 2.3.5, SQLAlchemy 2.0.52, pynbody 2.8.0 and the existing native module. Used the Makefile commands directly because make was unavailable. Tested the same tree in two independent working directories.
- `python -m pytest -q -m "not data and not slow" --tb=short -rs` in the project environment passed 2,180 cases in 257.51 s. Seven optional pandas cases skipped and eight cases were deselected.
- The standard fixture downloaded the official Gadget and AREPO packages. All six data tests passed. With pandas 3.1.2 added only to a temporary import path, `python -m pytest -q -rs --tb=short` passed all 2,195 cases in 272.07 s, including the seven pandas cases and both slow builds. Both runs emitted the known empty-selection warning in the result-query test.
- Package Ruff, mypy on 151 sources, distribution versions, uv lock, both quickstarts, the bilingual index and whitespace checks passed. The import graph still has 466 startup edges without cycles, 562 total internal edges and eight deferred cyclic groups. Hosted jobs for the new branch remain outstanding.
- After updating the records, 27 documentation and layer checks passed. All 199 local file links in the changed Markdown resolved. A separate Ruff comparison of the four test files in this pass found no new diagnostics. The catalogue test file retains the 114 pre-existing findings outside package lint.

本轮已补齐上次缺失的外部数据与 pandas 验证。两套测试使用相同源码，未改项目依赖、公共导入、原生实现或存储格式。工作项保持 review，等待独立的跨平台验证与待确认事项决策。

## 2026-12-13 · Integration check

- State: done
- Done: [PR #62](https://github.com/wx-ys/pynbody-extras/pull/62) merged. The [PR checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48990432537) and [post-merge checks](https://github.com/wx-ys/pynbody-extras/actions/runs/48991651037) passed on Windows, Ubuntu and macOS. Hosted runs exclude external data. The Windows run above includes both official fixtures.
- Verification: The separate follow-ups are linked in the review table. No new numerical or persistence policy was approved.
- Next: Keep this record through the retention window.
