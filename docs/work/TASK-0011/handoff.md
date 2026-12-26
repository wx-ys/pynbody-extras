## 2026-12-20 · TASK-0011 · review

A local YAML check initially found push, pull request and dispatch events.
After the change it found only manual dispatch. It verified the three
platforms, PostgreSQL, optional inputs, checkout revisions and absence of
PR payload references. The active automatic run was cancelled. No workflow
was dispatched to test the change. The 28 local CI metrics, journal,
work-item and guide checks passed. The package and tests are unchanged
from the full 2,696-test run on `ee6ad18`.

本地解析起初检测到推送、PR 和手动事件，修改后仅保留手动触发。
已核对三平台矩阵、PostgreSQL、可选输入、基线与候选提交及 PR 上下文。
已取消运行中的自动作业，未为验证本次修改额外启动远程任务。
本地 CI 指标、日志对比、工作项和指南检查共 28 项通过。程序与测试代码
保持在全量 2,696 项已通过的 `ee6ad18` 版本。

## 2026-12-26 · Integration check

- State: done
- Done: [PR #74](https://github.com/wx-ys/pynbody-extras/pull/74) merged on 2026-12-20 at [`d84b6ef`](https://github.com/wx-ys/pynbody-extras/commit/d84b6efbf9f5566959a89017a7423c8f6bc7db8c).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
